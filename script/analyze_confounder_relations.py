#!/usr/bin/env python3
"""
对 hybrid golden 数据集中每题的 8 条 confounder 两两判断关系。

用法:
  PYTHONPATH=src uv run --no-sync python script/analyze_confounder_relations.py \
    [--manager MODEL] [--max-workers N] [--output PATH] [--limit N]

输出:
  - {output}.jsonl: 每个 pair 的判断结果
  - {output}_stats.json: 聚合统计
"""

import os, sys, json, argparse
from pathlib import Path
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from utils.llm_api import load_api_chat_completion
from prompts import render_prompt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manager", default="Qwen3.5-9B", help="Manager model for relation classification")
    ap.add_argument("--max-workers", type=int, default=50, help="Concurrent workers")
    ap.add_argument("--output", default="results/confounder_relations", help="Output path prefix")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of questions (0=all)")
    return ap.parse_args()


def classify_relation(client, m1_text, m2_text, question, m1_date="", m2_date=""):
    """调用 LLM 判断两条记忆的关系。"""
    prompt = render_prompt(
        "RD_0_relation_classify.jinja",
        m_new=m1_text,
        m_old=m2_text,
        question=question,
        USER="the user",
    )

    resp = client.get_response_chat(
        [{"role": "user", "content": prompt}],
        max_new_tokens=256,
        temperature=0,
    )

    if not resp:
        return None

    # 提取关系标签（简单规则，优先匹配大写标签）
    resp_upper = resp.upper()
    for rel in ["IND", "EQV", "OSN", "NSO", "CON"]:
        if rel in resp_upper:
            return rel
    return "PARSE_FAIL"


def process_pair(client, item, i, j):
    """处理单个 pair，返回一条结果记录。"""
    qid = item["question_id"]
    question = item["question"]
    dists = item["distractors"]
    d1, d2 = dists[i], dists[j]
    rel = classify_relation(
        client,
        d1["text"],
        d2["text"],
        question,
        d1.get("date", ""),
        d2.get("date", ""),
    )
    return {
        "qid": qid,
        "question": question,
        "pair_idx": (i, j),
        "m1_text": d1["text"],
        "m2_text": d2["text"],
        "m1_source": d1.get("source", "?"),
        "m2_source": d2.get("source", "?"),
        "relation": rel,
    }


def main():
    args = parse_args()

    # 加载数据
    data_path = REPO / "data/preprocessed/longmemeval_s_hybrid_golden.json"
    with open(data_path) as f:
        data = json.load(f)

    questions = [x for x in data if not x.get("abstention")]
    if args.limit > 0:
        questions = questions[:args.limit]

    print(f"Loaded {len(questions)} questions from {data_path}")
    print(f"Manager model: {args.manager}")
    print(f"Max workers: {args.max_workers}")
    print(f"Expected pairs: {len(questions) * 28}")

    # 准备输出
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_path.with_suffix(".jsonl")
    stats_path = output_path.with_name(output_path.name + "_stats.json")

    # 加载 LLM 客户端
    client = load_api_chat_completion(args.manager, async_=False)

    # 构建所有 pair 任务
    all_pairs = []
    for item in questions:
        dists = item.get("distractors", [])
        if len(dists) < 2:
            continue
        for i, j in combinations(range(len(dists)), 2):
            all_pairs.append((item, i, j))

    print(f"Total pairs to classify: {len(all_pairs)}")

    # pair 级并发，完成一对立即写入
    rel_counts = Counter()
    total_pairs = 0
    with open(jsonl_path, "w") as fout:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {executor.submit(process_pair, client, item, i, j): (item, i, j)
                       for item, i, j in all_pairs}
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
                try:
                    r = future.result()
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fout.flush()
                    rel_counts[r["relation"]] += 1
                    total_pairs += 1
                except Exception as e:
                    item, i, j = futures[future]
                    print(f"Error on {item['question_id']} pair ({i},{j}): {e}")

    print(f"\nSaved {total_pairs} pairs to {jsonl_path}")

    # 聚合统计
    total = total_pairs

    stats = {
        "total_questions": len(questions),
        "total_pairs": total_pairs,
        "relation_counts": dict(rel_counts),
        "relation_percentages": {k: round(v/total*100, 2) for k, v in rel_counts.items()},
        "manager_model": args.manager,
    }

    with open(stats_path, "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n=== Relation Distribution ===")
    for rel in ["IND", "EQV", "OSN", "NSO", "CON", "PARSE_FAIL"]:
        count = rel_counts.get(rel, 0)
        pct = count / total * 100 if total > 0 else 0
        print(f"  {rel:12s}: {count:5d} ({pct:5.2f}%)")

    print(f"\nStats saved to {stats_path}")


if __name__ == "__main__":
    main()
