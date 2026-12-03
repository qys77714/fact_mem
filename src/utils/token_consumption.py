"""Token 消耗离线统计核心逻辑。

从新 artifact 布局的 trace 产物（ingest trace / agent trace）中聚合各灌库方法的
LLM token 消耗。口径说明：

- prompt tokens：用 gemma4-26B 的 chat template 对 request.messages 编码后计数，
  与 vllm 实际发送的 prompt 一致。
- completion tokens：对 trace 中记录的 response 可见文本计数（thinking 文本未被
  trace 记录，因此是真实消耗的下界）。
- 失败的 LLM 调用同样计入 prompt tokens（请求真实发送过）。
- 写库文本（memory_operation 事件中非空的 after.text）对应一次 embedding 调用，
  单独汇总为 embedding 侧消耗。
"""
import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple


def extract_llm_usage(event: dict) -> Optional[Tuple[str, List[dict], str]]:
    """从 trace 事件中提取 LLM 调用信息。

    返回 (purpose, messages, response_text)；非 llm_interaction 事件返回 None。
    失败调用也返回（prompt 已真实发送）；response 缺失视为空串。
    """
    if event.get("event_type") != "llm_interaction":
        return None
    messages = (event.get("request") or {}).get("messages") or []
    response = event.get("response") or ""
    return event["purpose"], messages, response


def encode_prompt(messages: List[dict], tokenizer) -> List[int]:
    """按 chat template 渲染 messages 并编码为 token id 序列（与 vllm 实际发送一致）。"""
    if not messages:
        return []
    rendered = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    return tokenizer.encode(rendered)


def count_prompt_tokens(messages: List[dict], tokenizer) -> int:
    """按 chat template 编码 messages，返回 prompt token 数。"""
    return len(encode_prompt(messages, tokenizer))


def count_completion_tokens(text: str, tokenizer) -> int:
    """对模型输出文本（无需 template）计数。"""
    if not text:
        return 0
    return len(tokenizer.encode(text))


def _update_prefix(prefix: List[int], ids: List[int]) -> List[int]:
    """返回 prefix 与 ids 的公共 token 前缀。"""
    n = min(len(prefix), len(ids))
    k = 0
    while k < n and prefix[k] == ids[k]:
        k += 1
    return prefix[:k]


@dataclass
class EpisodeUsage:
    """单个 episode trace 的聚合结果。"""

    llm_calls_by_purpose: dict = field(default_factory=dict)
    llm_prompt_tokens_by_purpose: dict = field(default_factory=dict)
    llm_completion_tokens_by_purpose: dict = field(default_factory=dict)
    # 每 purpose 的 episode 内公共 prompt token 前缀（KV-cache 复用分析用）
    prompt_prefix_by_purpose: dict = field(default_factory=dict)
    memory_texts: List[str] = field(default_factory=list)

    @property
    def llm_prompt_tokens(self) -> int:
        return sum(self.llm_prompt_tokens_by_purpose.values())

    @property
    def llm_completion_tokens(self) -> int:
        return sum(self.llm_completion_tokens_by_purpose.values())

    @property
    def llm_total_tokens(self) -> int:
        return self.llm_prompt_tokens + self.llm_completion_tokens

    @property
    def llm_calls(self) -> int:
        return sum(self.llm_calls_by_purpose.values())


def aggregate_episode_trace(trace_path: str, tokenizer) -> EpisodeUsage:
    """聚合一个 episode 的 trace jsonl 文件。文件不存在时返回空结果。"""
    usage = EpisodeUsage()
    try:
        with open(trace_path) as f:
            lines = f.readlines()
    except OSError:
        return usage

    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        extracted = extract_llm_usage(event)
        if extracted is not None:
            purpose, messages, response = extracted
            ids = encode_prompt(messages, tokenizer)
            usage.llm_calls_by_purpose[purpose] = usage.llm_calls_by_purpose.get(purpose, 0) + 1
            usage.llm_prompt_tokens_by_purpose[purpose] = (
                usage.llm_prompt_tokens_by_purpose.get(purpose, 0) + len(ids)
            )
            if purpose not in usage.prompt_prefix_by_purpose:
                usage.prompt_prefix_by_purpose[purpose] = ids
            else:
                usage.prompt_prefix_by_purpose[purpose] = _update_prefix(
                    usage.prompt_prefix_by_purpose[purpose], ids
                )
            usage.llm_completion_tokens_by_purpose[purpose] = (
                usage.llm_completion_tokens_by_purpose.get(purpose, 0)
                + count_completion_tokens(response, tokenizer)
            )
            # RD 融合产物写库（ANSWER_FUSE_ADD/UPDATE）时会被嵌入；
            # 融合文本即 fuse LLM 调用的 response（fusion_enabled=true 时）
            if "fuse" in purpose and response:
                usage.memory_texts.append(response)
        elif event.get("event_type") == "memory_operation":
            after = event.get("after") or {}
            text = after.get("text")
            if text:
                usage.memory_texts.append(text)

    return usage


def aggregate_answer_trace(trace_path: str, tokenizer) -> EpisodeUsage:
    """聚合 answer 阶段的 agent_trace 文件（question_answer 事件，prompt 为已渲染字符串）。"""
    usage = EpisodeUsage()
    try:
        with open(trace_path) as f:
            lines = f.readlines()
    except OSError:
        return usage

    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event_type") != "question_answer":
            continue
        prompt = event.get("prompt") or ""
        response = event.get("response") or ""
        ids = tokenizer.encode(prompt) if prompt else []
        usage.llm_calls_by_purpose["answer"] = usage.llm_calls_by_purpose.get("answer", 0) + 1
        usage.llm_prompt_tokens_by_purpose["answer"] = (
            usage.llm_prompt_tokens_by_purpose.get("answer", 0) + len(ids)
        )
        if "answer" not in usage.prompt_prefix_by_purpose:
            usage.prompt_prefix_by_purpose["answer"] = ids
        else:
            usage.prompt_prefix_by_purpose["answer"] = _update_prefix(
                usage.prompt_prefix_by_purpose["answer"], ids
            )
        usage.llm_completion_tokens_by_purpose["answer"] = (
            usage.llm_completion_tokens_by_purpose.get("answer", 0)
            + len(tokenizer.encode(response))
        )

    return usage


_RUN_KIND_PATTERNS = {
    "rd_addall": "rd_addall_add_all+relation_decision",
    "mem0": "mem0_mem0",
    "evm": "evm_evermemos",
}


def find_run_dir(runs_root: str, filler: str, model: str, kind: str, tl: int) -> Path:
    """在 runs 根目录下按 filler/model/kind/token limit 定位唯一 run 目录。"""
    pattern = _RUN_KIND_PATTERNS[kind]
    prefix = f"lme_s_hybrid_filler_{filler.lower()}_{model}_{pattern}_tl{tl}--"
    matches = [p for p in Path(runs_root).glob(prefix + "*") if p.is_dir()]
    if not matches:
        raise FileNotFoundError(f"No run dir matches {prefix}* under {runs_root}")
    if len(matches) > 1:
        raise RuntimeError(f"Multiple run dirs match {prefix}*: {[m.name for m in matches]}")
    return matches[0]


def _stdev(values: List[int]) -> float:
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values)


def _mean(values: List[float]) -> float:
    return statistics.mean(values) if values else 0.0


def summarize_usages(usages: List[EpisodeUsage]) -> dict:
    """汇总多个 episode 的 usage：总量 / 每 episode 均值±样本标准差。

    除无 cache 口径外，另给 KV-cache 复用口径：所有调用共享的全局 token 前缀
    （= 各 episode LCP 的公共前缀）在每次出现的 episode 中只计 1 次，动态部分逐次计。
    """
    n = len(usages)
    prompts = [u.llm_prompt_tokens for u in usages]
    completions = [u.llm_completion_tokens for u in usages]
    totals = [u.llm_total_tokens for u in usages]
    calls = [u.llm_calls for u in usages]
    n_memories = [len(u.memory_texts) for u in usages]

    # 全局公共前缀（跨所有 episode）
    global_prefix: dict = {}
    for u in usages:
        for purpose, prefix in u.prompt_prefix_by_purpose.items():
            if purpose not in global_prefix:
                global_prefix[purpose] = prefix
            else:
                global_prefix[purpose] = _update_prefix(global_prefix[purpose], prefix)

    # KV-cache 口径：每 purpose 的全局共享前缀总计只计 1 次，动态部分逐次计。
    # per-episode 视图 = 动态部分 + 全局前缀均摊到 episode（mean = total / n 自然成立）
    shared_prefix_sum = sum(len(g) for g in global_prefix.values())
    kv_prompts = []
    for u in usages:
        dynamic = 0
        for purpose, g in global_prefix.items():
            ep_total = u.llm_prompt_tokens_by_purpose.get(purpose, 0)
            ep_calls = u.llm_calls_by_purpose.get(purpose, 0)
            dynamic += ep_total - ep_calls * len(g)
        kv_prompts.append(dynamic + shared_prefix_sum / max(n, 1))
    kv_totals = [kv_prompts[i] + completions[i] for i in range(n)]

    return {
        "n_episodes": n,
        "llm_prompt_tokens": {"total": sum(prompts), "mean": _mean(prompts), "std": _stdev(prompts)},
        "llm_completion_tokens": {
            "total": sum(completions),
            "mean": _mean(completions),
            "std": _stdev(completions),
        },
        "llm_total_tokens": {"total": sum(totals), "mean": _mean(totals), "std": _stdev(totals)},
        "llm_calls": {"total": sum(calls), "mean": _mean(calls), "std": _stdev(calls)},
        "memory_texts": {"total": sum(n_memories), "mean": _mean(n_memories), "std": _stdev(n_memories)},
        # KV-cache 复用口径（全局前缀只计一次/出现 episode）
        "llm_prompt_tokens_kv": {"total": sum(kv_prompts), "mean": _mean(kv_prompts), "std": _stdev(kv_prompts)},
        "llm_total_tokens_kv": {"total": sum(kv_totals), "mean": _mean(kv_totals), "std": _stdev(kv_totals)},
        "global_prefix_tokens_by_purpose": {
            purpose: len(g) for purpose, g in global_prefix.items()
        },
    }


# hash 可能含非十六进制字母（如 e061b84g），用 [0-9a-z] 宽松匹配
_EPISODE_FILE_RE = re.compile(r"^(?:gpt4_)?(?P<key>[0-9a-z]{8})(?:_.*)?\.jsonl$")


def _dedupe_episode_files(paths: List[Path]) -> List[Path]:
    """同一 episode 可能有多份 trace 变体（如 0862e8bf.jsonl 与 0862e8bf_abs.jsonl），
    取 mtime 最新的一份；gpt4_ 前缀为旧命名（episode 名仍是 8 位 hash）。"""
    best: dict = {}
    for p in paths:
        m = _EPISODE_FILE_RE.match(p.name)
        if not m:
            continue
        key = m.group("key")
        if key not in best or p.stat().st_mtime > best[key].stat().st_mtime:
            best[key] = p
    return sorted(best.values())


def summarize_ingest_trace_dir(trace_dir: str, tokenizer) -> Tuple[List[EpisodeUsage], dict]:
    """扫描 ingest trace 目录下所有 episode trace 文件（去重变体），返回
    (per-episode usages, summary)。"""
    paths = _dedupe_episode_files(list(Path(trace_dir).glob("*.jsonl")))
    usages = []
    for path in paths:
        usages.append(aggregate_episode_trace(str(path), tokenizer))
    return usages, summarize_usages(usages)


def load_stage_ids(run_dir: Path) -> dict:
    """读 run 的 stages.json，返回 {method: {stage_name: stage_id}}。

    stages.json 中每个 stage 的值是完整描述 dict，这里只提取 stage_id。
    """
    with open(run_dir / "stages.json") as f:
        stages = json.load(f)
    return {
        method: {stage: info["stage_id"] for stage, info in stage_dict.items()}
        for method, stage_dict in stages["methods"].items()
    }


def summarize_purpose_breakdown(usages: List[EpisodeUsage]) -> dict:
    """跨 episode 汇总每类 LLM 调用的次数与 prompt/completion token 总量。"""
    out: dict = {}
    for u in usages:
        purposes = (
            set(u.llm_calls_by_purpose)
            | set(u.llm_prompt_tokens_by_purpose)
            | set(u.llm_completion_tokens_by_purpose)
        )
        for p in purposes:
            d = out.setdefault(p, {"calls": 0, "prompt_total": 0, "completion_total": 0})
            d["calls"] += u.llm_calls_by_purpose.get(p, 0)
            d["prompt_total"] += u.llm_prompt_tokens_by_purpose.get(p, 0)
            d["completion_total"] += u.llm_completion_tokens_by_purpose.get(p, 0)
    return out


_EPISODE_DIR_RE = re.compile(r"^(?:gpt4_)?(?P<key>[0-9a-z]{8})(?:_.*)?$")


def _dedupe_episode_dirs(root: Path) -> List[Path]:
    """ingest 产物目录级去重：同一 episode 多份目录（如 0862e8bf / 0862e8bf_abs）
    取 mtime 最新；gpt4_ 前缀为旧命名。"""
    best: dict = {}
    for d in root.iterdir():
        if not d.is_dir():
            continue
        m = _EPISODE_DIR_RE.match(d.name)
        if not m:
            continue
        key = m.group("key")
        if key not in best or d.stat().st_mtime > best[key].stat().st_mtime:
            best[key] = d
    return [best[k] for k in sorted(best)]


def compute_efficiency_metrics(methods: dict, base_method: str = "add_all") -> dict:
    """对 analyze() 产出的 methods 结果计算派生效率指标。

    返回 {method: {kv_reuse_rate, tokens_per_correct, marginal_tokens_per_1pt}}：
    - kv_reuse_rate：KV-cache 可复用的 prompt 比例（1 − KV/no-cache）
    - tokens_per_correct：每道正确题的总 LLM token（KV 口径）
    - marginal_tokens_per_1pt：相对 baseline 方法每提升 1 个准确率百分点的边际 token
    分母为 0 或 baseline 无增益时对应值为 None。
    """
    base_acc = methods[base_method]["accuracy"]
    out: dict = {}
    for name, m in methods.items():
        ing = m["ingest"]
        prompt_mean = ing["llm_prompt_tokens"]["mean"]
        prompt_kv_mean = ing["llm_prompt_tokens_kv"]["mean"]
        kv_total_mean = ing["llm_total_tokens_kv"]["mean"]
        acc = m["accuracy"]

        reuse = 1 - prompt_kv_mean / prompt_mean if prompt_mean > 0 else None
        tok_corr = kv_total_mean / acc if acc > 0 else None
        delta_points = (acc - base_acc) * 100
        marginal = kv_total_mean / delta_points if delta_points > 0 else None
        out[name] = {
            "kv_reuse_rate": reuse,
            "tokens_per_correct": tok_corr,
            "marginal_tokens_per_1pt": marginal,
        }
    return out


def count_store_text_tokens(store_root: str, tokenizer) -> Tuple[List[int], dict]:
    """统计 ingest 向量库中记忆文本的 token 数。

    扫 <store_root>/<episode_dir>/texts.json（目录级去重），返回
    (每 episode 文本总 tokens, 汇总)。汇总含 memory_count（条数）与
    text_tokens（文本总 tokens）的 total/mean/std，及 mean_memory_tokens（平均每条）。"""
    per_episode: List[int] = []
    per_episode_count: List[int] = []
    for ep_dir in _dedupe_episode_dirs(Path(store_root)):
        texts_file = ep_dir / "texts.json"
        if not texts_file.exists():
            continue
        texts = json.load(open(texts_file))
        per_episode_count.append(len(texts))
        per_episode.append(sum(len(tokenizer.encode(t)) for t in texts))

    total_count = sum(per_episode_count)
    total_tokens = sum(per_episode)
    return per_episode, {
        "n_episodes": len(per_episode),
        "memory_count": {
            "total": total_count,
            "mean": _mean(per_episode_count),
            "std": _stdev(per_episode_count),
        },
        "text_tokens": {
            "total": total_tokens,
            "mean": _mean(per_episode),
            "std": _stdev(per_episode),
        },
        "mean_memory_tokens": total_tokens / total_count if total_count else 0.0,
    }
