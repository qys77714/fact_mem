"""token_consumption 核心函数测试：trace 事件解析 + gemma4 tokenizer 计数 + per-episode 聚合。"""
import json

import pytest

from utils.token_consumption import (
    EpisodeUsage,
    aggregate_answer_trace,
    aggregate_episode_trace,
    compute_efficiency_metrics,
    count_completion_tokens,
    count_prompt_tokens,
    count_store_text_tokens,
    extract_llm_usage,
    find_run_dir,
    load_stage_ids,
    summarize_ingest_trace_dir,
    summarize_purpose_breakdown,
    summarize_usages,
)


@pytest.fixture(scope="session")
def gemma_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("google/gemma-4-26B-A4B-it")


def _llm_event(purpose="lme_candidate_relation_decision_classify_relation", status="ok",
               content="Compare two facts: OLD FACT: the user likes coffee. NEW FACT: the user loves espresso.",
               response='{"relation": "IND"}'):
    return {
        "event_type": "llm_interaction",
        "purpose": purpose,
        "status": status,
        "request": {"messages": [{"role": "user", "content": content}]},
        "response": response,
    }


class TestExtractLlmUsage:
    def test_returns_none_for_non_llm_events(self):
        assert extract_llm_usage({"event_type": "scope_start"}) is None
        assert extract_llm_usage({"event_type": "memory_operation"}) is None

    def test_parses_purpose_messages_and_response(self):
        event = _llm_event()
        purpose, messages, response = extract_llm_usage(event)
        assert purpose == "lme_candidate_relation_decision_classify_relation"
        assert messages == event["request"]["messages"]
        assert response == '{"relation": "IND"}'

    def test_failed_calls_are_counted_with_empty_completion(self):
        # 失败的调用真实发送过 prompt（消耗 token），计入；response 缺失 → 空串
        event = _llm_event(status="error", response=None)
        purpose, messages, response = extract_llm_usage(event)
        assert purpose is not None
        assert response == ""

    def test_missing_response_field_treated_as_empty(self):
        event = _llm_event(response='{"relation": "IND"}')
        del event["response"]
        _, _, response = extract_llm_usage(event)
        assert response == ""


class TestTokenCounting:
    def test_prompt_tokens_match_chat_template_encoding(self, gemma_tokenizer):
        messages = [{"role": "user", "content": "Compare two facts about the SAME user."}]
        expected = gemma_tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        assert count_prompt_tokens(messages, gemma_tokenizer) == len(gemma_tokenizer.encode(expected))

    def test_prompt_tokens_grow_with_content_length(self, gemma_tokenizer):
        short = [{"role": "user", "content": "a"}]
        long = [{"role": "user", "content": "a" * 500}]
        assert count_prompt_tokens(short, gemma_tokenizer) < count_prompt_tokens(long, gemma_tokenizer)

    def test_completion_tokens_count_plain_text(self, gemma_tokenizer):
        text = '{"relation": "IND"}'
        assert count_completion_tokens(text, gemma_tokenizer) == len(gemma_tokenizer.encode(text))

    def test_empty_completion_is_zero_tokens(self, gemma_tokenizer):
        assert count_completion_tokens("", gemma_tokenizer) == 0


class TestAggregateEpisodeTrace:
    def test_aggregates_calls_tokens_and_memory_texts(self, gemma_tokenizer, tmp_path):
        events = [
            {"event_type": "scope_start", "purpose": "lme_candidate_ingest_episode"},
            _llm_event(purpose="classify", response='{"relation": "IND"}'),
            _llm_event(purpose="classify", status="error", response=None),
            _llm_event(purpose="fuse", response="the user loves espresso and prefers it in the morning"),
            {"event_type": "memory_operation", "operation": "ADD",
             "after": {"text": "the user loves espresso"}},
            {"event_type": "memory_operation", "operation": "DELETE", "after": None},
        ]
        trace_file = tmp_path / "ep1.jsonl"
        with open(trace_file, "w") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")

        usage = aggregate_episode_trace(str(trace_file), gemma_tokenizer)

        assert usage.llm_calls_by_purpose == {"classify": 2, "fuse": 1}
        assert usage.llm_prompt_tokens_by_purpose["classify"] > 0
        assert usage.llm_prompt_tokens_by_purpose["fuse"] > 0
        # error 调用计入 prompt tokens 且不贡献 completion
        assert usage.llm_completion_tokens_by_purpose["fuse"] > 0
        assert usage.llm_completion_tokens_by_purpose["classify"] == count_completion_tokens(
            '{"relation": "IND"}', gemma_tokenizer
        )
        # 写库嵌入文本 = 非空 after.text（DELETE 跳过）+ fuse 融合产物 response
        assert sorted(usage.memory_texts) == [
            "the user loves espresso",
            "the user loves espresso and prefers it in the morning",
        ]

    def test_skips_missing_trace_file(self, gemma_tokenizer, tmp_path):
        usage = aggregate_episode_trace(str(tmp_path / "nope.jsonl"), gemma_tokenizer)
        assert usage.llm_calls_by_purpose == {}
        assert usage.memory_texts == []

    def test_fuse_response_counts_as_embedded_text(self, gemma_tokenizer, tmp_path):
        # ANSWER_FUSE_ADD 的 after=None，但融合产物写库时会被嵌入；
        # 融合文本就是 fuse LLM 调用的 response
        events = [
            _llm_event(purpose="lme_candidate_relation_decision_answer_fuse",
                       response="the user switched from espresso to pour-over coffee"),
            {"event_type": "memory_operation", "operation": "ANSWER_FUSE_ADD", "after": None},
        ]
        trace_file = tmp_path / "ep1.jsonl"
        with open(trace_file, "w") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")

        usage = aggregate_episode_trace(str(trace_file), gemma_tokenizer)

        assert usage.memory_texts == ["the user switched from espresso to pour-over coffee"]

    def test_non_fuse_response_not_counted_as_embedded_text(self, gemma_tokenizer, tmp_path):
        events = [_llm_event(purpose="classify", response='{"relation": "IND"}')]
        trace_file = tmp_path / "ep1.jsonl"
        with open(trace_file, "w") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")

        usage = aggregate_episode_trace(str(trace_file), gemma_tokenizer)

        assert usage.memory_texts == []

    def test_tracks_shared_prompt_prefix_per_purpose(self, gemma_tokenizer, tmp_path):
        # 同一 purpose 的两个调用共享前缀 → LCP 记录其公共 token 前缀
        # （token LCP 是两条渲染序列的逐 token 公共前缀，不一定是公共文本的编码）
        events = [
            _llm_event(purpose="classify", content="Instruction: X. OLD: apple. NEW: pear."),
            _llm_event(purpose="classify", content="Instruction: X. OLD: apple. NEW: orange."),
            _llm_event(purpose="fuse", content="Other template. A and B."),
        ]
        trace_file = tmp_path / "ep1.jsonl"
        with open(trace_file, "w") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")

        usage = aggregate_episode_trace(str(trace_file), gemma_tokenizer)

        def enc(content):
            return gemma_tokenizer.encode(
                gemma_tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    add_generation_prompt=True, tokenize=False,
                )
            )

        ids1 = enc("Instruction: X. OLD: apple. NEW: pear.")
        ids2 = enc("Instruction: X. OLD: apple. NEW: orange.")
        n_common = 0
        while n_common < min(len(ids1), len(ids2)) and ids1[n_common] == ids2[n_common]:
            n_common += 1
        assert usage.prompt_prefix_by_purpose["classify"] == ids1[:n_common]
        # fuse 只有一次调用，prefix = 其完整 token 序列
        assert len(usage.prompt_prefix_by_purpose["fuse"]) > 0


class TestAggregateAnswerTrace:
    def test_counts_prompt_and_response_tokens(self, gemma_tokenizer, tmp_path):
        prompt = "You are a memory-augmented assistant. Answer the question."
        response = "The answer is 42."
        trace_file = tmp_path / "ep1.jsonl"
        with open(trace_file, "w") as f:
            f.write(json.dumps(
                {"event_type": "question_answer", "prompt": prompt, "response": response}
            ) + "\n")

        usage = aggregate_answer_trace(str(trace_file), gemma_tokenizer)

        assert usage.llm_calls == 1
        assert usage.llm_prompt_tokens == len(gemma_tokenizer.encode(prompt))
        assert usage.llm_completion_tokens == len(gemma_tokenizer.encode(response))
        assert usage.memory_texts == []


class TestFindRunDir:
    def _make(self, root, name):
        (root / name).mkdir(parents=True)

    def test_matches_by_filler_model_kind_and_tl(self, tmp_path):
        self._make(tmp_path, "lme_s_hybrid_filler_n4_gemma4-26b_rd_addall_add_all+relation_decision_tl256--abc123")
        self._make(tmp_path, "lme_s_hybrid_filler_n4_gemma4-26b_rd_addall_add_all+relation_decision_tl512--xyz789")
        self._make(tmp_path, "lme_s_hybrid_filler_n2_gemma4-26b_rd_addall_add_all+relation_decision_tl256--q")
        self._make(tmp_path, "lme_s_hybrid_filler_n4_gemma4-e4b_rd_addall_add_all+relation_decision_tl256--q")
        self._make(tmp_path, "lme_s_hybrid_filler_n4_gemma4-26b_mem0_mem0_tl256--m")
        self._make(tmp_path, "lme_s_hybrid_filler_n4_gemma4-26b_evm_evermemos_tl256--e")

        found = find_run_dir(str(tmp_path), filler="N4", model="gemma4-26b", kind="rd_addall", tl=256)
        assert found.name == "lme_s_hybrid_filler_n4_gemma4-26b_rd_addall_add_all+relation_decision_tl256--abc123"

    def test_raises_when_no_run_matches(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            find_run_dir(str(tmp_path), filler="N8", model="gemma4-26b", kind="mem0", tl=128)


class TestLoadStageIds:
    def test_extracts_stage_ids_from_nested_stage_dicts(self, tmp_path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        with open(run_dir / "stages.json", "w") as f:
            json.dump({"methods": {
                "add_all": {
                    "ingest": {"stage": "ingest", "stage_id": "ing111", "method": "add_all"},
                    "answer": {"stage": "answer", "stage_id": "ans222", "method": "add_all"},
                    "judge": {"stage": "judge", "stage_id": "jud333", "method": "add_all"},
                },
                "relation_decision": {
                    "ingest": {"stage": "ingest", "stage_id": "ing444", "method": "relation_decision"},
                    "answer": {"stage": "answer", "stage_id": "ans555", "method": "relation_decision"},
                },
            }}, f)

        ids = load_stage_ids(run_dir)

        assert ids["add_all"] == {"ingest": "ing111", "answer": "ans222", "judge": "jud333"}
        assert ids["relation_decision"] == {"ingest": "ing444", "answer": "ans555"}


class TestSummarizeUsages:
    def test_aggregates_totals_means_and_std(self):
        u1 = EpisodeUsage()
        u1.llm_calls_by_purpose = {"classify": 2}
        u1.llm_prompt_tokens_by_purpose = {"classify": 100}
        u1.llm_completion_tokens_by_purpose = {"classify": 10}
        u1.memory_texts = ["text one", "text two"]

        u2 = EpisodeUsage()
        u2.llm_calls_by_purpose = {"classify": 4}
        u2.llm_prompt_tokens_by_purpose = {"classify": 300}
        u2.llm_completion_tokens_by_purpose = {"classify": 30}
        u2.memory_texts = ["text three"]

        summary = summarize_usages([u1, u2])

        assert summary["n_episodes"] == 2
        assert summary["llm_prompt_tokens"]["total"] == 400
        assert summary["llm_prompt_tokens"]["mean"] == 200
        assert summary["llm_prompt_tokens"]["std"] == pytest.approx(141.421356, rel=1e-5)
        assert summary["llm_total_tokens"]["total"] == 440
        assert summary["llm_calls"]["total"] == 6
        assert summary["llm_calls"]["mean"] == 3
        # memory_texts 汇总为条数，token 数由调用方计算
        assert summary["memory_texts"]["total"] == 3

    def test_empty_list_yields_zero_summary(self):
        summary = summarize_usages([])
        assert summary["n_episodes"] == 0
        assert summary["llm_total_tokens"]["total"] == 0

    def test_kv_cache_prompt_counts_shared_prefix_once(self, gemma_tokenizer, tmp_path):
        # ep1: 两个调用共享 "Instruction: X. OLD: apple. NEW: " 前缀
        ep1 = tmp_path / "ep1.jsonl"
        with open(ep1, "w") as f:
            f.write(json.dumps(_llm_event(
                purpose="classify", content="Instruction: X. OLD: apple. NEW: pear.")) + "\n")
            f.write(json.dumps(_llm_event(
                purpose="classify", content="Instruction: X. OLD: apple. NEW: orange.")) + "\n")
        # ep2: 一个调用，与 ep1 共享 "Instruction: X. OLD: " 前缀
        ep2 = tmp_path / "ep2.jsonl"
        with open(ep2, "w") as f:
            f.write(json.dumps(_llm_event(
                purpose="classify", content="Instruction: X. OLD: banana. NEW: kiwi.")) + "\n")

        usages = [aggregate_episode_trace(str(p), gemma_tokenizer) for p in (ep1, ep2)]
        summary = summarize_usages(usages)

        def enc(content):
            return gemma_tokenizer.encode(
                gemma_tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    add_generation_prompt=True, tokenize=False,
                )
            )

        def token_lcp(seqs):
            n_common = 0
            while all(n_common < len(s) and s[n_common] == seqs[0][n_common] for s in seqs):
                n_common += 1
            return n_common

        ids1 = enc("Instruction: X. OLD: apple. NEW: pear.")
        ids2 = enc("Instruction: X. OLD: apple. NEW: orange.")
        ids3 = enc("Instruction: X. OLD: banana. NEW: kiwi.")
        t1, t2, t3 = len(ids1), len(ids2), len(ids3)
        # 全局 token 前缀 = 三条序列的逐 token 公共前缀
        global_prefix_len = token_lcp([ids1, ids2, ids3])
        expected_kv_total = global_prefix_len + (t1 - global_prefix_len) + (t2 - global_prefix_len) + (t3 - global_prefix_len)

        assert summary["llm_prompt_tokens_kv"]["total"] == expected_kv_total
        assert summary["llm_prompt_tokens_kv"]["mean"] == pytest.approx(expected_kv_total / 2)
        # 无 cache 口径不变
        assert summary["llm_prompt_tokens"]["total"] == t1 + t2 + t3
        # 全局前缀 token 数记录在案
        assert summary["global_prefix_tokens_by_purpose"]["classify"] == global_prefix_len
        # completion 不变，KV 口径 total = KV prompt + completion
        comp = count_completion_tokens('{"relation": "IND"}', gemma_tokenizer)
        assert summary["llm_total_tokens_kv"]["total"] == expected_kv_total + 3 * comp


class TestSummarizeIngestTraceDir:
    def test_scans_all_episodes_and_summarizes(self, gemma_tokenizer, tmp_path):
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        with open(trace_dir / "001be529.jsonl", "w") as f:
            f.write(json.dumps(_llm_event(purpose="classify", response='{"relation": "IND"}')) + "\n")
        with open(trace_dir / "0a05b494.jsonl", "w") as f:
            f.write(json.dumps(_llm_event(purpose="classify", response='{"relation": "EQV"}')) + "\n")
            f.write(json.dumps(_llm_event(purpose="classify", response='{"relation": "CON"}')) + "\n")
        # 非 trace 文件应被忽略
        (trace_dir / "notes.txt").write_text("ignore me")

        usages, summary = summarize_ingest_trace_dir(str(trace_dir), gemma_tokenizer)

        assert len(usages) == 2
        assert summary["n_episodes"] == 2
        assert summary["llm_calls"]["mean"] == 1.5
        assert summary["llm_prompt_tokens"]["total"] > 0

    def test_dedupes_episode_variants_by_latest_mtime(self, gemma_tokenizer, tmp_path):
        import os

        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        # 同一 episode 的两次运行：regular（旧、中断）与 _abs（新、完整）
        regular = trace_dir / "0862e8bf.jsonl"
        abs_variant = trace_dir / "0862e8bf_abs.jsonl"
        regular.write_text(json.dumps(_llm_event(purpose="classify")) + "\n")
        abs_variant.write_text(
            json.dumps(_llm_event(purpose="classify")) + "\n"
            + json.dumps(_llm_event(purpose="fuse", response="fused text")) + "\n"
        )
        os.utime(regular, (1_000_000, 1_000_000))          # 旧
        os.utime(abs_variant, (2_000_000, 2_000_000))      # 新
        # gpt4_ 前缀旧命名是独立 episode
        gpt4 = trace_dir / "gpt4_0a05b494.jsonl"
        gpt4.write_text(json.dumps(_llm_event(purpose="classify")) + "\n")
        os.utime(gpt4, (1_000_000, 1_000_000))

        usages, summary = summarize_ingest_trace_dir(str(trace_dir), gemma_tokenizer)

        assert len(usages) == 2
        assert summary["n_episodes"] == 2
        assert summary["llm_calls"]["total"] == 3
        # 0862e8bf 取的是 _abs 变体（含 fuse → memory_texts 有条目）
        assert summary["memory_texts"]["total"] == 1

    def test_accepts_non_hex_chars_in_episode_hash(self, gemma_tokenizer, tmp_path):
        # 真实数据存在 hash 含非十六进制字母的文件名（如 gpt4_e061b84g.jsonl）
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        (trace_dir / "gpt4_e061b84g.jsonl").write_text(
            json.dumps(_llm_event(purpose="classify")) + "\n"
        )

        usages, summary = summarize_ingest_trace_dir(str(trace_dir), gemma_tokenizer)

        assert len(usages) == 1
        assert summary["llm_calls"]["total"] == 1


class TestSummarizePurposeBreakdown:
    def test_aggregates_totals_per_purpose(self, gemma_tokenizer, tmp_path):
        ep1 = tmp_path / "ep1.jsonl"
        with open(ep1, "w") as f:
            f.write(json.dumps(_llm_event(purpose="classify", response='{"relation": "IND"}')) + "\n")
            f.write(json.dumps(_llm_event(purpose="fuse", response="fused memory text")) + "\n")
        ep2 = tmp_path / "ep2.jsonl"
        with open(ep2, "w") as f:
            f.write(json.dumps(_llm_event(purpose="classify", response='{"relation": "CON"}')) + "\n")

        usages = [aggregate_episode_trace(str(p), gemma_tokenizer) for p in (ep1, ep2)]
        breakdown = summarize_purpose_breakdown(usages)

        assert breakdown["classify"]["calls"] == 2
        assert breakdown["classify"]["prompt_total"] > 0
        assert breakdown["fuse"]["calls"] == 1
        assert breakdown["fuse"]["completion_total"] == count_completion_tokens(
            "fused memory text", gemma_tokenizer
        )


class TestCountStoreTextTokens:
    def test_counts_texts_per_episode_with_dir_dedup(self, gemma_tokenizer, tmp_path):
        import os

        store_root = tmp_path / "ingest"
        ep1 = store_root / "001be529"
        ep1.mkdir(parents=True)
        (ep1 / "texts.json").write_text(json.dumps(["short memory", "a longer memory text"]))
        # gpt4_ 前缀目录是合法 episode；_abs 变体与主目录同 episode → 取 mtime 最新
        ep2 = store_root / "gpt4_0a05b494"
        ep2.mkdir()
        (ep2 / "texts.json").write_text(json.dumps(["one"]))
        ep2_abs = store_root / "0a05b494_abs"
        ep2_abs.mkdir()
        (ep2_abs / "texts.json").write_text(json.dumps(["one", "two", "three"]))
        os.utime(ep2, (1_000_000, 1_000_000))
        os.utime(ep2_abs, (2_000_000, 2_000_000))

        per_episode, summary = count_store_text_tokens(str(store_root), gemma_tokenizer)

        # 两个 episode：001be529（2 条）与 0a05b494（取 _abs 变体 3 条）
        tok1 = sum(len(gemma_tokenizer.encode(t)) for t in ["short memory", "a longer memory text"])
        tok2 = sum(len(gemma_tokenizer.encode(t)) for t in ["one", "two", "three"])
        assert per_episode == [tok1, tok2]
        assert summary["n_episodes"] == 2
        assert summary["memory_count"]["total"] == 5
        assert summary["text_tokens"]["total"] == tok1 + tok2
        # 平均每条记忆 tokens
        assert summary["mean_memory_tokens"] == pytest.approx((tok1 + tok2) / 5)


class TestComputeEfficiencyMetrics:
    def _method(self, prompt_mean, prompt_kv_mean, kv_total_mean, completion_mean, acc):
        return {
            "ingest": {
                "llm_prompt_tokens": {"mean": prompt_mean, "total": 0, "std": 0},
                "llm_prompt_tokens_kv": {"mean": prompt_kv_mean, "total": 0, "std": 0},
                "llm_completion_tokens": {"mean": completion_mean, "total": 0, "std": 0},
                "llm_total_tokens_kv": {"mean": kv_total_mean, "total": 0, "std": 0},
            },
            "accuracy": acc,
        }

    def test_computes_reuse_tokens_per_correct_and_marginal(self):
        methods = {
            "add_all": self._method(0, 0, 0, 0, 0.4766),
            "relation_decision": self._method(456592, 24786, 26683, 1897, 0.8000),
            "mem0": self._method(55103, 16791, 28254, 11463, 0.7128),
        }

        metrics = compute_efficiency_metrics(methods, base_method="add_all")

        rd = metrics["relation_decision"]
        assert rd["kv_reuse_rate"] == pytest.approx(1 - 24786 / 456592)
        assert rd["tokens_per_correct"] == pytest.approx(26683 / 0.8)
        assert rd["marginal_tokens_per_1pt"] == pytest.approx(26683 / ((0.8 - 0.4766) * 100))
        mem0 = metrics["mem0"]
        assert mem0["marginal_tokens_per_1pt"] == pytest.approx(28254 / ((0.7128 - 0.4766) * 100))

    def test_base_method_has_no_marginal_and_zero_denominators_are_none(self):
        methods = {
            "add_all": self._method(0, 0, 0, 0, 0.4766),
            "bare": self._method(0, 0, 0, 0, 0.0),
        }
        metrics = compute_efficiency_metrics(methods, base_method="add_all")
        assert metrics["add_all"]["kv_reuse_rate"] is None
        assert metrics["add_all"]["marginal_tokens_per_1pt"] is None
        assert metrics["bare"]["tokens_per_correct"] is None
        assert metrics["bare"]["marginal_tokens_per_1pt"] is None
