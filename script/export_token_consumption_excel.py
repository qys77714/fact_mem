#!/usr/bin/env python3
"""
Export Token Consumption Metrics to Excel
=========================================
把 token 消耗分析结果（results/token_consumption/*.json）导出为 Excel：
  Sheet 1「指标表」   — 三方法（relation_decision / mem0 / evermemos）× 10 项指标
  Sheet 2「指标说明」 — 每项指标的定义、口径与论文脚注

用法:
  PYTHONPATH=src uv run --no-sync python script/export_token_consumption_excel.py \
      [--input results/token_consumption/token_consumption_n4_gemma4-26b_tl256.json]
"""

import argparse
import json
import os
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(Path(REPO) / "src") not in sys.path:
    sys.path.insert(0, str(Path(REPO) / "src"))

from utils.token_consumption import compute_efficiency_metrics  # noqa: E402

METHODS = ["relation_decision", "mem0", "evermemos"]

# (中文名, 英文名, 定义, 口径说明)
METRIC_DOCS = [
    (
        "LLM 调用次数/episode",
        "LLM Calls (per episode)",
        "灌库阶段每 episode 的 LLM 调用总次数。relation_decision = 关系分类 + 答题记忆融合；"
        "mem0 = 记忆操作决策；evermemos = 语义簇合并。",
        "统计 ingest trace 中 llm_interaction 事件数；失败的调用同样计入（请求真实发送）。",
    ),
    (
        "Prompt tokens（KV-cache 口径）",
        "Prompt Tokens (KV-cache)",
        "所有同类调用共享的 prompt token 前缀（全局最长公共前缀）只计 1 次，"
        "动态部分（如 OLD/NEW 事实文本）逐次计。",
        "在 chat-template 渲染后的 token 序列上按 gemma-4-26B-A4B-it tokenizer 计数；"
        "token 级理想复用上界（vLLM 实际按 block 对齐复用，略有损失）。",
    ),
    (
        "Completion tokens",
        "Completion Tokens",
        "LLM 输出文本的 token 数。",
        "只统计 trace 记录的可见输出（thinking 文本未记录），为真实消耗的下界。",
    ),
    (
        "总 LLM tokens（KV-cache 口径）",
        "Total LLM Tokens (KV-cache)",
        "Prompt tokens（KV-cache）+ Completion tokens。",
        "即前缀缓存复用下单 episode 灌库的 LLM 有效 token 总量。",
    ),
    (
        "KV 复用率",
        "KV Reuse Rate",
        "1 − Prompt(KV-cache)/Prompt(no-cache)：灌库 LLM 成本中可被前缀缓存吸收的比例。",
        "复用率越高，说明成本越集中于共享的指令前缀（部署时越省）。",
    ),
    (
        "每正确题的 token",
        "Tokens per Correct Answer",
        "总 LLM tokens（KV-cache）÷ 准确率：每得到一道正确回答所需的平均 LLM token。",
        "准确率来自 judge 阶段 metrics.json 的 overall_accuracy（470 题）。",
    ),
    (
        "边际 token / +1 准确率百分点",
        "Marginal Tokens per +1 Acc. Point",
        "总 LLM tokens（KV-cache）÷ 相对 add_all 基线的准确率增量（百分点）。"
        "衡量「每提升 1 个准确率百分点需要多花多少 token」。",
        "add_all 为零 LLM 成本基线（accuracy = 47.66%）。",
    ),
    (
        "库中记忆条数/episode",
        "Memories per Episode",
        "灌库结束后最终向量库中的记忆条数（每 episode 平均）。",
        "统计 ingest 向量库 texts.json 条目数；relation_decision 的库含 primary/evidence/"
        "答题记忆三层，mem0 会合并去重，evermemos 保留合并后的 evidence 行。",
    ),
    (
        "平均每条记忆长度",
        "Mean Memory Length (tokens)",
        "库中每条记忆文本的平均 token 数。",
        "按 gemma-4-26B-A4B-it tokenizer 计数；衡量记忆的精炼程度。",
    ),
    (
        "Embedding tokens/episode",
        "Embedding Tokens (per episode)",
        "写库文本的 token 总量：每次写库操作对应的嵌入文本之和。",
        "relation_decision 含融合产物（fuse 输出）的嵌入；检索 query 的嵌入不计入。",
    ),
]

GENERAL_NOTES = [
    "数据集：LME hybrid，filler 等级 N4（每题 golden memory + 4 条 distractor），470 个 episode（30 条 abstention 排除）。",
    "模型配置：manager = gemma4-26B，answer = gemma4-26B（token limit 256），embedding = qwen3-embedding-0.6b。",
    "tokenizer 口径：所有文本统一用 gemma-4-26B-A4B-it 重算（trace 未存 API usage，重算使各方法同一把尺子）。",
    "judge（deepseek-v4-flash）与抽取阶段对所有方法共享，不计入本表。",
    "no-cache 口径（未启用前缀复用时，供参考）：relation_decision 458,489 / mem0 66,565 / evermemos 4,790 total LLM tok/episode。",
]


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def build_metrics_table(results: dict) -> tuple[list, list]:
    methods = results["methods"]
    eff = compute_efficiency_metrics(methods, base_method="add_all")
    header = [m[0] for m in METRIC_DOCS]
    rows = []
    for name in METHODS:
        m = methods[name]
        ing = m["ingest"]
        store = m["store_summary"]
        row = [
            round(ing["llm_calls"]["mean"], 1),
            round(ing["llm_prompt_tokens_kv"]["mean"], 1),
            round(ing["llm_completion_tokens"]["mean"], 1),
            round(ing["llm_total_tokens_kv"]["mean"], 1),
            eff[name]["kv_reuse_rate"],
            round(eff[name]["tokens_per_correct"], 1),
            round(eff[name]["marginal_tokens_per_1pt"], 1),
            round(store["memory_count"]["mean"], 2),
            round(store["mean_memory_tokens"], 2),
            round(m["embedding_tokens"]["mean"], 1),
        ]
        rows.append(row)
    return header, rows


def main():
    parser = argparse.ArgumentParser(description="Export token consumption metrics to Excel.")
    parser.add_argument(
        "--input",
        default=str(
            Path(REPO) / "results" / "token_consumption" / "token_consumption_n4_gemma4-26b_tl256.json"
        ),
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    results = load_results(args.input)
    header, rows = build_metrics_table(results)

    out_path = args.output or (str(Path(args.input).with_suffix(".xlsx")))
    wb = Workbook()

    # ---- Sheet 1: 指标表 ----
    ws = wb.active
    ws.title = "指标表"
    title_font = Font(bold=True, size=13)
    head_font = Font(bold=True, size=10)
    head_fill = PatternFill("solid", fgColor="D9E2F3")
    wrap = Alignment(wrap_text=True, vertical="top")
    center = Alignment(horizontal="center", vertical="top")

    ws["A1"] = (
        f"Token 消耗指标（LME hybrid N4 · gemma4-26B · tl256 · n=470 · per episode · KV-cache 口径）"
    )
    ws["A1"].font = title_font

    # 方法名（中文）
    method_cn = {
        "relation_decision": "relation_decision（本文方法）",
        "mem0": "mem0",
        "evermemos": "evermemos",
    }
    ws.cell(row=3, column=1, value="Method")
    for j, h in enumerate(header, start=2):
        c = ws.cell(row=3, column=j, value=h)
        c.font = head_font
        c.fill = head_fill
        c.alignment = wrap
    ws.cell(row=3, column=1).font = head_font
    ws.cell(row=3, column=1).fill = head_fill

    for i, row in enumerate(rows, start=4):
        ws.cell(row=i, column=1, value=method_cn[METHODS[i - 4]])
        for j, v in enumerate(row, start=2):
            cell = ws.cell(row=i, column=j, value=v)
            cell.alignment = center
            if isinstance(v, float) and 0 <= v <= 1 and j == 6:
                cell.number_format = "0.0%"

    note_row = 4 + len(rows) + 1
    ws.cell(row=note_row, column=1, value="通用口径").font = Font(bold=True)
    for k, note in enumerate(GENERAL_NOTES, start=1):
        c = ws.cell(row=note_row + k, column=1, value=f"{k}. {note}")
        c.alignment = wrap

    widths = [26] + [16] * len(header)
    for j, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w

    # ---- Sheet 2: 指标说明 ----
    ws2 = wb.create_sheet("指标说明")
    ws2["A1"] = "指标说明（论文表述用）"
    ws2["A1"].font = title_font
    doc_header = ["指标（中文）", "Metric (English)", "定义 Definition", "口径与脚注 Notes"]
    for j, h in enumerate(doc_header, start=1):
        c = ws2.cell(row=3, column=j, value=h)
        c.font = head_font
        c.fill = head_fill
    for i, (cn, en, definition, notes) in enumerate(METRIC_DOCS, start=4):
        ws2.cell(row=i, column=1, value=cn).alignment = wrap
        ws2.cell(row=i, column=2, value=en).alignment = wrap
        ws2.cell(row=i, column=3, value=definition).alignment = wrap
        ws2.cell(row=i, column=4, value=notes).alignment = wrap
    for j, w in enumerate([26, 30, 52, 52], start=1):
        ws2.column_dimensions[get_column_letter(j)].width = w

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    print(f"Excel 已保存: {out}")


if __name__ == "__main__":
    main()
