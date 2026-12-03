#!/usr/bin/env python3
"""
对 hybrid golden 数据集中每题的 confounder-golden pair 判断关系（双向）。

双向：
  - confounder 作为 NEW，golden 作为 OLD
  - golden 作为 NEW，confounder 作为 OLD

用法:
  PYTHONPATH=src uv run --no-sync python script/analyze_confounder_golden_relations.py \
    [--manager MODEL] [--max-workers N] [--output PATH] [--limit N]

输出:
  - {output}.jsonl: 每个 pair 的判断结果
  - {output}_stats.json: 聚合统计
"""

import os, sys, json, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from utils.llm_api import load_api_chat_completion
from prompts import render_prompt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manager", default="Qwen3.5-9B")
    ap.add_argument("--max-workers", type=int, default=50)
    ap.add_argument("--output", default="results/confounder_golden_relations")
    ap.add_argument("--limit", type=int, default=0)
    return ap.parse_args()


def classify_relation(client, m_new, m_old):
    """调用 LLM 判断两条记忆的关系（m_new 为 NEW FACT，m_old 为 OLD FACT）。"""
    prompt = render_prompt(
        "RD_0_relation_classify.jinja",
        m_new=m_new,
        m_old=m_old,
        USER="the user",
    )
    resp = client.get_response_chat(
        [{"role": "user", "content": prompt}],
        max_new_tokens=256,
        temperature=0,
    )
    if not resp:
        return None
    resp_upper = resp.upper()
    for rel in ["IND", "EQV", "OSN", "NSO", "CON"]:
        if rel in resp_upper:
            return rel
    return "PARSE_FAIL"


def process_pair(client, task):
    """处理单个 pair。"""
    r = classify_relation(client, task["m_new_text"], task["m_old_text"])
    return {**task, "relation": r}


def main():
    args = parse_args()

    data_path = REPO / "data/preprocessed/longmemeval_s_hybrid_golden.json"
    with open(data_path) as f:
        data = json.load(f)

    questions = [x for x in data if not x.get("abstention")]
    if args.limit > 0:
        questions = questions[:args.limit]

    # 构建所有双向 pair
    all_tasks = []
    for item in questions:
        qid = item["question_id"]
        question = item["question"]
        goldens = item.get("golden_memory", [])
        dists = item.get("distractors", [])
        for gi, g in enumerate(goldens):
            for di, d in enumerate(dists):
                # 方向1: confounder=NEW, golden=OLD
                all_tasks.append({
                    "qid": qid,
                    "question": question,
                    "direction": "conf_new__gold_old",
                    "gold_idx": gi,
                    "dist_idx": di,
                    "m_new_text": d["text"],
                    "m_old_text": g["text"],
                    "m_new_source": d.get("source", "?"),
                    "m_old_source": g.get("source", "?"),
                    "m_new_date": d.get("date", ""),
                    "m_old_date": g.get("date", ""),
                })
                # 方向2: golden=NEW, confounder=OLD
                all_tasks.append({
                    "qid": qid,
                    "question": question,
                    "direction": "gold_new__conf_old",
                    "gold_idx": gi,
                    "dist_idx": di,
                    "m_new_text": g["text"],
                    "m_old_text": d["text"],
                    "m_new_source": g.get("source", "?"),
                    "m_old_source": d.get("source", "?"),
                    "m_new_date": g.get("date", ""),
                    "m_old_date": d.get("date", ""),
                })

    print(f"Loaded {len(questions)} questions from {data_path}")
    print(f"Manager model: {args.manager}")
    print(f"Max workers: {args.max_workers}")
    print(f"Total pairs (双向): {len(all_tasks)}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_path.with_suffix(".jsonl")
    stats_path = output_path.with_name(output_path.name + "_stats.json")

    client = load_api_chat_completion(args.manager, async_=False)

    rel_counts = {"conf_new__gold_old": Counter(), "gold_new__conf_old": Counter()}
    total_pairs = 0

    with open(jsonl_path, "w") as fout:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {executor.submit(process_pair, client, t): t for t in all_tasks}
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
                try:
                    r = future.result()
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fout.flush()
                    rel_counts[r["direction"]][r["relation"]] += 1
                    total_pairs += 1
                except Exception as e:
                    t = futures[future]
                    print(f"Error on {t['qid']} ({t['direction']}): {e}")

    print(f"\nSaved {total_pairs} pairs to {jsonl_path}")

    # 聚合统计（分方向 + 合计）
    combined = Counter()
    for c in rel_counts.values():
        combined.update(c)
    total = sum(combined.values())

    stats = {
        "total_questions": len(questions),
        "total_pairs": total_pairs,
        "manager_model": args.manager,
        "by_direction": {
            d: {
                "counts": dict(rel_counts[d]),
                "percentages": {k: round(v / sum(rel_counts[d].values()) * 100, 2)
                                for k, v in rel_counts[d].items()},
            }
            for d in rel_counts
        },
        "combined": {
            "counts": dict(combined),
            "percentages": {k: round(v / total * 100, 2) for k, v in combined.items()},
        },
    }

    with open(stats_path, "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n=== conf_new / gold_old ===")
    c1 = rel_counts["conf_new__gold_old"]
    t1 = sum(c1.values())
    for rel in ["IND", "EQV", "OSN", "NSO", "CON", "PARSE_FAIL"]:
        cnt = c1.get(rel, 0)
        print(f"  {rel:12s}: {cnt:5d} ({cnt/t1*100:.1f}%)" if t1 else f"  {rel}: 0")

    print(f"\n=== gold_new / conf_old ===")
    c2 = rel_counts["gold_new__conf_old"]
    t2 = sum(c2.values())
    for rel in ["IND", "EQV", "OSN", "NSO", "CON", "PARSE_FAIL"]:
        cnt = c2.get(rel, 0)
        print(f"  {rel:12s}: {cnt:5d} ({cnt/t2*100:.1f}%)" if t2 else f"  {rel}: 0")

    print(f"\nStats saved to {stats_path}")


if __name__ == "__main__":
    main()
