#!/usr/bin/env python3
"""
Token Consumption Analysis
==========================
离线统计各灌库方法的 token 消耗（不重跑实验，纯读 artifacts trace）。

指标口径（论文说明）：
  - prompt tokens：gemma-4-26B-A4B-it chat template 对 request.messages 编码（ingest）
    或对已渲染 prompt 字符串编码（answer），与 vllm 实际发送内容一致。
  - completion tokens：trace 中记录的可见输出文本（thinking 未记录 → 真实消耗的下界）。
  - embedding tokens：每次写库操作（memory_operation，非空 after.text）对应的嵌入文本。
  - judge 调用（deepseek-v4-flash）对所有方法相同，不计入。
  - 失败的 LLM 调用计入 prompt tokens（请求真实发送过）。

用法:
  PYTHONPATH=src uv run --no-sync python script/analyze_token_consumption.py \
      --filler N4 --model gemma4-26b --tl 256
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(Path(REPO) / "src") not in sys.path:
    sys.path.insert(0, str(Path(REPO) / "src"))

from utils.token_consumption import (  # noqa: E402
    aggregate_answer_trace,
    count_store_text_tokens,
    find_run_dir,
    load_stage_ids,
    summarize_ingest_trace_dir,
    summarize_purpose_breakdown,
    summarize_usages,
)

METHOD_KINDS = [
    # (报告名, run kind, stages.json 中的 method 名)
    ("add_all", "rd_addall", "add_all"),
    ("relation_decision", "rd_addall", "relation_decision"),
    ("mem0", "mem0", "mem0"),
    ("evermemos", "evm", "evermemos"),
]

# stages.json 中 method 名 → ingest artifact 目录名
INGEST_DIR_NAMES = {
    "add_all": "add_all",
    "relation_decision": "relation_decision",
    "mem0": "mem0",
    "evermemos": "evermemos",
}


def count_memory_tokens(usages: list, tokenizer) -> dict:
    """per-episode 写库文本的 token 总数统计（embedding 侧消耗）。"""
    per_ep = [sum(len(tokenizer.encode(t)) for t in u.memory_texts) for u in usages]
    return summarize_per_episode(per_ep)


def summarize_answer_dir(trace_dir: Path, tokenizer) -> dict:
    """扫 answer agent_trace 目录，汇总 per-episode answer 消耗。"""
    usages = []
    for path in sorted(trace_dir.glob("*.jsonl")):
        usages.append(aggregate_answer_trace(str(path), tokenizer))
    return summarize_usages(usages)


def summarize_per_episode(values: list) -> dict:
    """total / mean / std（样本标准差，n<2 时为 0）。"""
    n = len(values)
    if n == 0:
        return {"total": 0, "mean": 0.0, "std": 0.0}
    mean = sum(values) / n
    if n < 2:
        std = 0.0
    else:
        var = sum((v - mean) ** 2 for v in values) / (n - 1)
        std = var ** 0.5
    return {"total": sum(values), "mean": mean, "std": std}


def short_purpose(purpose: str) -> str:
    """把完整 purpose 名缩为简短标签。"""
    labels = {
        "mem0_decide_memory_operations": "mem0_decide",
        "evermemos_consolidate_cluster": "consolidate",
    }
    for key in ("classify", "verify", "fuse", "answer"):
        if key in purpose:
            return key
    return labels.get(purpose, purpose)


def read_accuracy(judge_dir: Path) -> float:
    """从 judge/<method>/<id>/metrics.json 读 overall_accuracy。"""
    matches = list(judge_dir.glob("*/metrics.json"))
    if not matches:
        raise FileNotFoundError(f"No metrics.json under {judge_dir}")
    with open(matches[0]) as f:
        return json.load(f).get("overall_accuracy", 0.0)


def analyze(filler: str, model: str, tl: int, runs_root: Path, ingest_root: Path,
            tokenizer) -> dict:
    results = {"filler": filler, "model": model, "tl": tl, "methods": {}}
    run_dirs = {
        kind: find_run_dir(str(runs_root), filler, model, kind, tl)
        for kind in {"rd_addall", "mem0", "evm"}
    }
    stage_ids = {kind: load_stage_ids(d) for kind, d in run_dirs.items()}

    for report_name, run_kind, method in METHOD_KINDS:
        ids = stage_ids[run_kind][method]
        # ingest
        ingest_trace = ingest_root / INGEST_DIR_NAMES[method] / ids["ingest"] / "trace"
        usages, ingest_summary = summarize_ingest_trace_dir(str(ingest_trace), tokenizer)
        # embedding 侧：写库文本 tokens
        embedding_tokens = count_memory_tokens(usages, tokenizer)
        # answer
        answer_dir = run_dirs[run_kind] / "answer" / method / ids["answer"] / "agent_trace"
        answer_summary = summarize_answer_dir(answer_dir, tokenizer)
        # accuracy
        judge_dir = run_dirs[run_kind] / "judge" / method
        accuracy = read_accuracy(judge_dir)

        # 调用构成（跨 episode 聚合）
        calls_by_purpose = defaultdict(int)
        for u in usages:
            for purpose, n in u.llm_calls_by_purpose.items():
                calls_by_purpose[short_purpose(purpose)] += n
        n_episodes = ingest_summary["n_episodes"]

        mean_llm_total = ingest_summary["llm_total_tokens"]["mean"]
        mean_llm_total_kv = ingest_summary["llm_total_tokens_kv"]["mean"]
        # 每 1% 准确率的 LLM token 成本（ingest 阶段，无 cache / KV-cache 两口径）
        tokens_per_1pct = mean_llm_total / (accuracy * 100) if accuracy > 0 else None
        tokens_per_1pct_kv = mean_llm_total_kv / (accuracy * 100) if accuracy > 0 else None

        results["methods"][report_name] = {
            "ingest": ingest_summary,
            "ingest_calls_by_purpose": dict(calls_by_purpose),
            "purpose_breakdown": summarize_purpose_breakdown(usages),
            "store_summary": count_store_text_tokens(
                str(ingest_root / INGEST_DIR_NAMES[method] / ids["ingest"]), tokenizer
            )[1],
            "embedding_tokens": embedding_tokens,
            "answer": answer_summary,
            "accuracy": accuracy,
            "tokens_per_1pct_acc": tokens_per_1pct,
            "tokens_per_1pct_acc_kv": tokens_per_1pct_kv,
            "ingest_dir": str(ingest_trace),
            "n_episodes": n_episodes,
        }
    return results


def fmt(value, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return f"{value:,}"


def render_markdown(results: dict) -> str:
    lines = [
        f"# Token 消耗统计：LME hybrid {results['filler']} · {results['model']} · tl{results['tl']}",
        "",
        "口径：gemma-4-26B-A4B-it tokenizer 统一重算；completion 为可见文本下界（thinking 未记录）；"
        "judge 调用不计；embedding tokens 按写库文本计；失败 LLM 调用计入 prompt。",
        "KV-cache 口径：同类调用共享的 token 前缀（全局 LCP）只计 1 次，动态部分逐次计"
        "（token 级理想复用上界，vllm 实际按 block 对齐略有损失）。",
        "",
        "## Ingest 阶段（记忆管理，per episode）",
        "",
        "| Method | LLM calls | 构成 | Prompt tok | Prompt tok (KV) | Completion tok | Total LLM tok | Total LLM tok (KV) | Embedding tok |",
        "|--------|----------:|------|-----------:|----------------:|---------------:|--------------:|-------------------:|--------------:|",
    ]
    for name, m in results["methods"].items():
        ing = m["ingest"]
        calls = f"{fmt(ing['llm_calls']['mean'])}"
        composition = ", ".join(
            f"{short}: {n}" for short, n in sorted(m["ingest_calls_by_purpose"].items())
        )
        lines.append(
            f"| {name} | {calls} | {composition} | "
            f"{fmt(ing['llm_prompt_tokens']['mean'])} ± {fmt(ing['llm_prompt_tokens']['std'])} | "
            f"{fmt(ing['llm_prompt_tokens_kv']['mean'])} ± {fmt(ing['llm_prompt_tokens_kv']['std'])} | "
            f"{fmt(ing['llm_completion_tokens']['mean'])} ± {fmt(ing['llm_completion_tokens']['std'])} | "
            f"{fmt(ing['llm_total_tokens']['mean'])} ± {fmt(ing['llm_total_tokens']['std'])} | "
            f"{fmt(ing['llm_total_tokens_kv']['mean'])} ± {fmt(ing['llm_total_tokens_kv']['std'])} | "
            f"{fmt(m['embedding_tokens']['mean'])} ± {fmt(m['embedding_tokens']['std'])} |"
        )
    lines += [
        "",
        "## Answer 阶段（推理，per episode）",
        "",
        "| Method | Prompt tok | Prompt tok (KV) | Completion tok | Total LLM tok | Total LLM tok (KV) |",
        "|--------|-----------:|----------------:|---------------:|--------------:|-------------------:|",
    ]
    for name, m in results["methods"].items():
        a = m["answer"]
        lines.append(
            f"| {name} | {fmt(a['llm_prompt_tokens']['mean'])} ± {fmt(a['llm_prompt_tokens']['std'])} | "
            f"{fmt(a['llm_prompt_tokens_kv']['mean'])} ± {fmt(a['llm_prompt_tokens_kv']['std'])} | "
            f"{fmt(a['llm_completion_tokens']['mean'])} ± {fmt(a['llm_completion_tokens']['std'])} | "
            f"{fmt(a['llm_total_tokens']['mean'])} ± {fmt(a['llm_total_tokens']['std'])} | "
            f"{fmt(a['llm_total_tokens_kv']['mean'])} ± {fmt(a['llm_total_tokens_kv']['std'])} |"
        )
    lines += [
        "",
        "## Token 效率（accuracy 来自 judge metrics.json；KV 口径为共享前缀计 1 次）",
        "",
        "| Method | Accuracy | Ingest tok/ep (no cache) | tokens per 1% acc | Ingest tok/ep (KV) | tokens per 1% acc (KV) |",
        "|--------|---------:|-------------------------:|------------------:|-------------------:|-----------------------:|",
    ]
    for name, m in results["methods"].items():
        lines.append(
            f"| {name} | {m['accuracy']:.4f} | {fmt(m['ingest']['llm_total_tokens']['mean'])} | "
            f"{fmt(m['tokens_per_1pct_acc'])} | "
            f"{fmt(m['ingest']['llm_total_tokens_kv']['mean'])} | {fmt(m['tokens_per_1pct_acc_kv'])} |"
        )
    lines += [
        "",
        "## 成本结构（每类调用的构成与平均长度）",
        "",
        "| Method | 调用类型 | calls/ep | prompt tok/次 | completion tok/次 |",
        "|--------|---------|---------:|--------------:|------------------:|",
    ]
    for name, m in results["methods"].items():
        n_eps = m["n_episodes"]
        for purpose, d in sorted(m["purpose_breakdown"].items()):
            calls_per_ep = d["calls"] / n_eps if n_eps else 0
            lines.append(
                f"| {name} | {short_purpose(purpose)} | {fmt(calls_per_ep, 2)} | "
                f"{fmt(d['prompt_total'] / d['calls'] if d['calls'] else 0)} | "
                f"{fmt(d['completion_total'] / d['calls'] if d['calls'] else 0)} |"
            )
    lines += [
        "",
        "## 复用率与归一化效率（KV 口径）",
        "",
        "| Method | KV 复用率 | tok/正确题 | 边际 tok/+1 点准确率 |",
        "|--------|----------:|-----------:|--------------------:|",
    ]
    base = results["methods"]["add_all"]
    for name, m in results["methods"].items():
        ing = m["ingest"]
        prompt_total = ing["llm_prompt_tokens"]["mean"]
        reuse = 1 - ing["llm_prompt_tokens_kv"]["mean"] / prompt_total if prompt_total > 0 else None
        tok_per_correct = (
            ing["llm_total_tokens_kv"]["mean"] / m["accuracy"] if m["accuracy"] > 0 else None
        )
        delta_acc_points = (m["accuracy"] - base["accuracy"]) * 100
        marginal = (
            ing["llm_total_tokens_kv"]["mean"] / delta_acc_points
            if delta_acc_points > 0 else None
        )
        reuse_str = f"{reuse * 100:.1f}%" if reuse is not None else "—"
        lines.append(
            f"| {name} | {reuse_str} | {fmt(tok_per_correct)} | {fmt(marginal)} |"
        )
    lines += [
        "",
        "## 记忆库指标（最终向量库）",
        "",
        "| Method | 记忆条数/ep | 库文本 tok/ep | 平均每条 tok |",
        "|--------|-----------:|-------------:|-------------:|",
    ]
    for name, m in results["methods"].items():
        s = m["store_summary"]
        lines.append(
            f"| {name} | {fmt(s['memory_count']['mean'], 2)} | {fmt(s['text_tokens']['mean'])} | "
            f"{fmt(s['mean_memory_tokens'], 2)} |"
        )
    lines += ["", f"n_episodes = {results['methods']['add_all']['n_episodes']}"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Token consumption analysis over ingest/answer traces.")
    parser.add_argument("--filler", default="N4", help="filler 等级，如 N4（默认）")
    parser.add_argument("--model", default="gemma4-26b", help="answer 模型（run 目录名片段）")
    parser.add_argument("--tl", type=int, default=256, help="token limit（定位 answer run）")
    parser.add_argument("--runs-root", default=str(Path(REPO) / "artifacts" / "runs"))
    parser.add_argument("--ingest-root", default=str(Path(REPO) / "artifacts" / "stages" / "ingest"))
    parser.add_argument("--output-dir", default=str(Path(REPO) / "results" / "token_consumption"))
    parser.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    print(f"加载 tokenizer: {args.tokenizer} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    results = analyze(
        filler=args.filler,
        model=args.model,
        tl=args.tl,
        runs_root=Path(args.runs_root),
        ingest_root=Path(args.ingest_root),
        tokenizer=tokenizer,
    )
    results["tokenizer"] = args.tokenizer

    markdown = render_markdown(results)
    print(markdown)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"token_consumption_{args.filler.lower()}_{args.model}_tl{args.tl}.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nJSON 已保存: {out_json}")


if __name__ == "__main__":
    main()
