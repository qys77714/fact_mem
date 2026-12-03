"""LME 抽取候选 + 五类关系分类；写库：桶内聚合后的有向弱边（EQUIV / ATTACH / UPDATE），不物理删除。"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.request
from typing import Any, Dict, List, Optional

from memory.base import RetrievedMemory
from memory.storage.local_faiss import LocalFaissDatabase
from memory.tracing import MemoryTraceLogger

from .cas_update import (
    metadata_for_new_primary,
)
from .memory_system_base import LmeCandidateMemorySystemBase
from .schemas import (
    LME_RELATION_CLASSIFICATION_RESPONSE_FORMAT,
)
from .relation_decision import LmeRelationDecision, decide_lme_update_relation_decision
from .prompts import (
    build_lme_answer_fuse_prompt,
    build_relation_classification_prompt,
)

logger = logging.getLogger(__name__)

_VALID_RELATIONS = frozenset({"IND", "EQV", "NSO", "OSN", "CON"})

# StartLux-Decision 后端：/v1/systemone choice 问题；标签定义同 script/eval_relation_startlux.py（basic 变体）。
STARTLUX_DEFAULT_URL = "http://127.0.0.1:8091/v1/systemone"
STARTLUX_INSTRUCTIONS = "What is the relation between OLD FACT and NEW FACT, two facts about the same user?"
STARTLUX_CRITERIA = {
    "IND": "Independent: both facts can be true at once, they are only loosely related, "
           "they concern different entities or attributes, or there is no strict entailment.",
    "EQV": "Equivalent: same truth conditions, each fact entails the other; the same thing reworded.",
    "OSN": "NEW FACT strictly entails OLD FACT: NEW is stronger, narrower or more specific "
           "about the same entity and attribute.",
    "NSO": "OLD FACT strictly entails NEW FACT: NEW is weaker, broader or less specific "
           "about the same entity and attribute.",
    "CON": "Contradiction: incompatible values for the same single-valued attribute of the same entity "
           "(residence, employer, favorite X, ...); time-explainable changes also count.",
}


def classify_relation_startlux(old: str, new: str, url: str, timeout: float = 60.0) -> Dict[str, Any]:
    """调 StartLux /v1/systemone，返回 {"choice": ..., "probabilities": {...}}。"""
    body = {
        "state": {"OLD FACT": old, "NEW FACT": new},
        "questions": {
            "relation": {"type": "choice", "instructions": STARTLUX_INSTRUCTIONS, "criteria": STARTLUX_CRITERIA}
        },
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["answers"]["relation"]


class LmeCandidateRelationDecisionMemorySystem(LmeCandidateMemorySystemBase):
    """relation_decision：召回 top-k 旧记忆 → 五类关系分类 → 按关系类型写入/替换。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._relation_system_en_template = (kwargs.pop("relation_system_en_template", None) or "").strip() or None
        self._relation_system_zh_template = (kwargs.pop("relation_system_zh_template", None) or "").strip() or None
        self._relation_backend = (kwargs.pop("relation_backend", "llm") or "llm")
        # 消融实验：active_relations 控制哪些关系类型生效，未列出的降级为 IND。
        # None = 全部生效；frozenset({"CON"}) = 仅冲突；frozenset({"CON","EQV"}) = 冲突+等价。
        raw_active = kwargs.pop("active_relations", None)
        self._active_relations: Optional[frozenset[str]] = (
            frozenset(str(r).strip().upper() for r in raw_active) if raw_active else None
        )
        self._condition_sim_threshold = float(kwargs.pop("condition_sim_threshold", 0.5))
        self._pairwise_sim_threshold = float(kwargs.pop("pairwise_sim_threshold", 0.7))
        self._fusion_enabled = bool(kwargs.pop("fusion_enabled", True))
        self._answer_fuse_max_new_tokens = int(kwargs.pop("answer_fuse_max_new_tokens", 512))
        trace_log_dir: Optional[str] = kwargs.get("trace_log_dir")
        super().__init__(*args, **kwargs)
        self.trace = MemoryTraceLogger(
            method="lme_candidate_relation_decision",
            log_dir=trace_log_dir or "logs/memory_trace",
            use_experiment_naming=trace_log_dir is not None,
        )

    def build_text_for_embedding(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> str:
        meta = metadata or {}
        primary = str(meta.get("primary_text") or text).strip()
        return primary or text

    def _classify_relation(
        self,
        m_old_text: str,
        m_new: str,
        trace_scope_id: Optional[str],
        trace: MemoryTraceLogger,
    ) -> str:
        if self._relation_backend == "startlux":
            return self._classify_relation_startlux(m_old_text, m_new, trace_scope_id, trace)
        user_prompt = build_relation_classification_prompt(
            m_old_text,
            m_new,
            language=self.language,
            template_en=self._relation_system_en_template,
            template_zh=self._relation_system_zh_template,
        )
        messages = [
            {"role": "user", "content": user_prompt},
        ]
        raw_response = None
        _t0 = time.perf_counter()
        try:
            raw_response = self.llm_client.get_response_chat(
                messages,
                max_new_tokens=self._relation_max_new_tokens,
                temperature=0,
                response_format=LME_RELATION_CLASSIFICATION_RESPONSE_FORMAT,
                verbose=False,
            )
            trace.log_llm_interaction(
                purpose="lme_candidate_relation_decision_classify_relation",
                messages=messages,
                response=raw_response,
                scope_id=trace_scope_id,
                metadata={"temperature": 0, "latency_ms": round((time.perf_counter() - _t0) * 1000.0, 2)},
            )
        except Exception as exc:
            trace.log_llm_interaction(
                purpose="lme_candidate_relation_decision_classify_relation",
                messages=messages,
                response=None,
                scope_id=trace_scope_id,
                metadata={"temperature": 0, "latency_ms": round((time.perf_counter() - _t0) * 1000.0, 2)},
                error=str(exc),
            )
            logger.warning("LME relation classification failed: %s", exc)
            return "IND"

        rel = self._parse_relation_label(raw_response)
        return rel if rel in _VALID_RELATIONS else "IND"

    def _classify_relation_startlux(
        self,
        m_old_text: str,
        m_new: str,
        trace_scope_id: Optional[str],
        trace: MemoryTraceLogger,
    ) -> str:
        url = os.getenv("STARTLUX_URL") or STARTLUX_DEFAULT_URL
        messages = [{"role": "user", "content": json.dumps({"OLD FACT": m_old_text, "NEW FACT": m_new}, ensure_ascii=False)}]
        _t0 = time.perf_counter()
        try:
            ans = classify_relation_startlux(m_old_text, m_new, url)
        except Exception as exc:
            trace.log_llm_interaction(
                purpose="lme_candidate_relation_decision_classify_relation",
                messages=messages,
                response=None,
                scope_id=trace_scope_id,
                metadata={"backend": "startlux", "latency_ms": round((time.perf_counter() - _t0) * 1000.0, 2)},
                error=str(exc),
            )
            logger.warning("StartLux relation classification failed: %s", exc)
            return "IND"
        trace.log_llm_interaction(
            purpose="lme_candidate_relation_decision_classify_relation",
            messages=messages,
            response={"relation": ans.get("choice"), "probabilities": ans.get("probabilities")},
            scope_id=trace_scope_id,
            metadata={"backend": "startlux", "latency_ms": round((time.perf_counter() - _t0) * 1000.0, 2)},
        )
        rel = str(ans.get("choice") or "").strip().upper()
        return rel if rel in _VALID_RELATIONS else "IND"

    def _apply_con_weak_updates(
        self,
        database: LocalFaissDatabase,
        new_row_id: str,
        con_update_ids: tuple[str, ...],
        m_new: str,
        chunk_scope: str,
        trace: MemoryTraceLogger,
    ) -> None:
        for mid in con_update_ids:
            ok = database.update_memory(
                mid,
                metadata_updates={
                    "memory_role": "evidence",
                    "parent_primary": new_row_id,
                    "edge": "UPDATE",
                },
            )
            trace.log_memory_operation(
                operation="UPDATE_REL",
                memory_id=mid,
                scope_id=chunk_scope,
                metadata={"m_new": m_new, "update_target": new_row_id},
                status="ok" if ok else "failed",
            )

    def _dense_candidates(self, database: LocalFaissDatabase, m_new: str) -> List[RetrievedMemory]:
        """Retrieve primaries with score >= pairwise threshold, then cap at related_top_k."""
        fact_emb = self._embed_texts([m_new])[0]
        search_k = max(self.related_memory_top_k * 8, 32)
        raw = database.search(
            fact_emb,
            search_k,
            only_primary=True,
        )
        filtered = [m for m in raw if m.score >= self._pairwise_sim_threshold]
        return filtered[: self.related_memory_top_k]

    def _run_pairwise_relation_decision(
        self,
        database: LocalFaissDatabase,
        m_new: str,
        metadata_base: dict[str, Any],
        session_idx: int,
        chunk_scope: str,
        trace: MemoryTraceLogger,
    ) -> int:
        candidates = self._dense_candidates(database, m_new)
        labeled = self._label_candidates(m_new, candidates, chunk_scope, trace)
        # 消融实验：仅保留 active_relations 中的关系类型，其余降级为 IND
        if self._active_relations is not None:
            labeled = [
                (mem, lab if lab in self._active_relations else "IND")
                for mem, lab in labeled
            ]
        plan = decide_lme_update_relation_decision(m_new, labeled)
        mb = dict(metadata_base)
        mb["lme_update_method"] = "relation_decision"
        ops, new_row_id = self._execute_lme_plan(
            database,
            m_new,
            mb,
            session_idx,
            chunk_scope,
            trace,
            plan,
        )
        # 关系成立 → 就地增量融合主 cluster 的答题记忆 C（仅用于回答问题）
        if new_row_id is not None and plan.outcome != "fresh_primary":
            self._update_answer_memory(
                database,
                m_new,
                new_row_id,
                plan,
                mb,
                session_idx,
                chunk_scope,
                trace,
            )
        return ops

    def _process_one_new_fact(
        self,
        database: LocalFaissDatabase,
        m_new: str,
        metadata_base: dict[str, Any],
        session_idx: int,
        chunk_scope: str,
        trace: MemoryTraceLogger,
    ) -> int:
        m_new = (m_new or "").strip()
        if not m_new:
            return 0

        return self._run_pairwise_relation_decision(
            database, m_new, metadata_base, session_idx, chunk_scope, trace
        )

    def _execute_lme_plan(
        self,
        database: LocalFaissDatabase,
        m_new: str,
        metadata_base: dict[str, Any],
        session_idx: int,
        chunk_scope: str,
        trace: MemoryTraceLogger,
        plan: LmeRelationDecision,
    ) -> tuple[int, Optional[str]]:
        """写库执行计划。返回 (写库行数, m_new 落地行 id)；行 id 供答题记忆 C 增量融合定位。"""
        con_ids = plan.con_update_ids
        date_s = str(metadata_base.get("date", ""))

        if plan.outcome == "equivalent_evidence":
            rid = plan.representative_id
            if not rid:
                return 0, None
            weak_id = self._add_evidence_row(
                database,
                m_new,
                dict(metadata_base),
                parent_id=rid,
                session_idx=session_idx,
                chunk_scope=chunk_scope,
                trace=trace,
                operation="ATTACH_EQUIVALENT",
                metadata_extra={"edge": "EQUIV"},
            )
            self._apply_con_weak_updates(database, weak_id, con_ids, m_new, chunk_scope, trace)
            return 1, weak_id

        if plan.outcome == "stronger_primary":
            meta = metadata_for_new_primary(metadata_base, m_new)
            emb = self._embed_texts([self.build_text_for_embedding(m_new, metadata=meta)])[0]
            new_id = database.add(
                text=m_new,
                source_index=f"session_{session_idx}",
                time=date_s,
                metadata=meta,
                embedding=emb,
            )
            trace.log_memory_operation(
                operation="ADD",
                memory_id=new_id,
                scope_id=chunk_scope,
                metadata={"m_new": m_new, "reason": plan.reason},
                after={
                    "text": m_new,
                    "source_index": f"session_{session_idx}",
                    "time": date_s,
                    "metadata": dict(meta),
                },
                status="ok",
            )
            self._apply_con_weak_updates(database, new_id, con_ids, m_new, chunk_scope, trace)
            for oid in plan.demote_ids:
                ok = database.update_memory(
                    oid,
                    metadata_updates={
                        "memory_role": "evidence",
                        "parent_primary": new_id,
                        "edge": "ATTACH",
                    },
                )
                trace.log_memory_operation(
                    operation="DEMOTE",
                    memory_id=oid,
                    scope_id=chunk_scope,
                    metadata={"m_new": m_new, "new_primary_id": new_id},
                    status="ok" if ok else "failed",
                )
            return 1, new_id

        if plan.outcome == "weaker_evidence":
            pid = plan.parent_id
            if not pid:
                return 0, None
            weak_id = self._add_evidence_row(
                database,
                m_new,
                dict(metadata_base),
                parent_id=pid,
                session_idx=session_idx,
                chunk_scope=chunk_scope,
                trace=trace,
                operation="ATTACH_EVIDENCE",
                metadata_extra={"edge": "ATTACH"},
            )
            self._apply_con_weak_updates(database, weak_id, con_ids, m_new, chunk_scope, trace)
            return 1, weak_id

        if plan.outcome == "conflict_update":
            meta = metadata_for_new_primary(metadata_base, m_new)
            emb = self._embed_texts([self.build_text_for_embedding(m_new, metadata=meta)])[0]
            new_id = database.add(
                text=m_new,
                source_index=f"session_{session_idx}",
                time=date_s,
                metadata=meta,
                embedding=emb,
            )
            trace.log_memory_operation(
                operation="ADD",
                memory_id=new_id,
                scope_id=chunk_scope,
                metadata={"m_new": m_new, "reason": plan.reason},
                after={
                    "text": m_new,
                    "source_index": f"session_{session_idx}",
                    "time": date_s,
                    "metadata": dict(meta),
                },
                status="ok",
            )
            self._apply_con_weak_updates(database, new_id, con_ids, m_new, chunk_scope, trace)
            return 1, new_id

        meta = metadata_for_new_primary(metadata_base, m_new)
        emb = self._embed_texts([self.build_text_for_embedding(m_new, metadata=meta)])[0]
        memory_id = database.add(
            text=m_new,
            source_index=f"session_{session_idx}",
            time=date_s,
            metadata=meta,
            embedding=emb,
        )
        trace.log_memory_operation(
            operation="ADD",
            memory_id=memory_id,
            scope_id=chunk_scope,
            metadata={"m_new": m_new, "reason": plan.reason},
            after={
                "text": m_new,
                "source_index": f"session_{session_idx}",
                "time": date_s,
                "metadata": dict(meta),
            },
            status="ok",
        )
        self._apply_con_weak_updates(database, memory_id, con_ids, m_new, chunk_scope, trace)
        return 1, memory_id

    # ------------------------------------------------------------------
    # 答题记忆 C：关系成立后就地增量融合（仅供答题检索，不参与后续关系判断）
    # ------------------------------------------------------------------
    def _plan_anchor_and_hide(
        self, plan: LmeRelationDecision, new_row_id: str
    ) -> Optional[tuple[str, str, str]]:
        """返回 (anchor_old_id, hide_primary_id, relation)。

        - CON/OSN：m_new 成主、old 降证据 → 隐藏 m_new(new_row_id)；anchor 取首个降级 old。
        - NSO/EQV：m_new 挂证据、old 仍是主 → 隐藏 old(=anchor)。
        其中 hide_primary_id 是融合后仍为 primary、但内容已并入 C 的那条原子，答题需隐藏它。
        """
        if plan.outcome == "conflict_update":
            if not plan.con_update_ids:
                return None
            return plan.con_update_ids[0], new_row_id, "CON"
        if plan.outcome == "stronger_primary":
            if not plan.demote_ids:
                return None
            return plan.demote_ids[0], new_row_id, "OSN"
        if plan.outcome == "weaker_evidence":
            if not plan.parent_id:
                return None
            return plan.parent_id, plan.parent_id, "NSO"
        if plan.outcome == "equivalent_evidence":
            if not plan.representative_id:
                return None
            return plan.representative_id, plan.representative_id, "EQV"
        return None

    def _update_answer_memory(
        self,
        database: LocalFaissDatabase,
        m_new: str,
        new_row_id: str,
        plan: LmeRelationDecision,
        metadata_base: dict[str, Any],
        session_idx: int,
        chunk_scope: str,
        trace: MemoryTraceLogger,
    ) -> None:
        anchor = self._plan_anchor_and_hide(plan, new_row_id)
        if anchor is None:
            return
        anchor_old_id, hide_primary_id, relation = anchor

        anchor_mem = database.get_memory(anchor_old_id)
        if anchor_mem is None:
            return

        # 主 cluster 现有 C：经 anchor old 的 answer_id 定位；没有则以 anchor old 文本起步
        existing_c_id = str((anchor_mem.metadata or {}).get("answer_id") or "").strip() or None
        existing_c = database.get_memory(existing_c_id) if existing_c_id else None
        current_memory = existing_c.text if existing_c is not None else anchor_mem.text
        # 两侧发生时间：供 EQV 模板区分「同一事件重复提及」与「事件多次发生」。
        current_memory_time = (existing_c.time if existing_c is not None else anchor_mem.time) or ""
        new_fact_time = str(metadata_base.get("date", "") or "")

        if self._fusion_enabled:
            fused_text = self._fuse_answer_memory(
                current_memory, m_new, relation, chunk_scope, trace,
                current_memory_time=current_memory_time,
                new_fact_time=new_fact_time,
            )
        else:
            # Ablation: no LLM fusion — select one raw text as answer memory
            if relation in ("OSN", "CON"):
                fused_text = m_new  # new fact is the primary
            else:  # NSO, EQV
                fused_text = (anchor_mem.text or "").strip()  # old fact remains primary
        if not fused_text:
            return

        emb = self._embed_texts([fused_text])[0]
        members = list((existing_c.metadata or {}).get("fused_member_ids", [])) if existing_c else []
        for mid in (anchor_old_id, new_row_id):
            if mid not in members:
                members.append(mid)

        if existing_c is not None:
            database.update_memory(
                existing_c_id,
                new_text=fused_text,
                new_embedding=emb,
                new_time=str(metadata_base.get("date", "")),
                metadata_updates={
                    "cluster_root": hide_primary_id,
                    "fused_member_ids": members,
                    "fused_member_count": len(members),
                },
            )
            c_id = existing_c_id
            op = "ANSWER_FUSE_UPDATE"
        else:
            c_meta = {
                **{k: v for k, v in metadata_base.items()
                   if k not in ("memory_role", "parent_primary", "edge", "answer_hidden", "answer_id")},
                "memory_role": "answer",
                "answer_fused": True,
                "cluster_root": hide_primary_id,
                "fused_member_ids": members,
                "fused_member_count": len(members),
                "lme_update_method": "relation_decision_answer_fuse",
            }
            c_id = database.add(
                text=fused_text,
                source_index=f"session_{session_idx}",
                time=str(metadata_base.get("date", "")),
                metadata=c_meta,
                embedding=emb,
            )
            op = "ANSWER_FUSE_ADD"

        # 内容已进 C 的那条原子在答题检索隐藏；后续关系判断仍可见（answer_hidden≠stale）
        database.update_memory(
            hide_primary_id,
            metadata_updates={"answer_hidden": True, "answer_id": c_id},
        )
        # anchor old 也指向同一条 C（CON/OSN 下它已是 evidence，仅作可追溯）
        if anchor_old_id != hide_primary_id:
            database.update_memory(
                anchor_old_id,
                metadata_updates={"answer_id": c_id},
            )
        trace.log_memory_operation(
            operation=op,
            memory_id=c_id,
            scope_id=chunk_scope,
            metadata={
                "relation": relation,
                "hide_primary_id": hide_primary_id,
                "anchor_old_id": anchor_old_id,
                "members": members,
            },
            status="ok",
        )

    def _fuse_answer_memory(
        self,
        current_memory: str,
        new_fact: str,
        relation: str,
        chunk_scope: str,
        trace: MemoryTraceLogger,
        *,
        current_memory_time: str = "",
        new_fact_time: str = "",
    ) -> str:
        """LLM 增量融合 current_memory + new_fact → 新 C 文本；失败回退拼接。"""
        prompt = build_lme_answer_fuse_prompt(
            current_memory,
            new_fact,
            relation,
            current_memory_time=current_memory_time,
            new_fact_time=new_fact_time,
        )
        messages = [{"role": "user", "content": prompt}]
        _t0 = time.perf_counter()
        try:
            raw = self.llm_client.get_response_chat(
                messages,
                max_new_tokens=self._answer_fuse_max_new_tokens,
                temperature=0,
                verbose=False,
            )
            trace.log_llm_interaction(
                purpose="lme_candidate_relation_decision_answer_fuse",
                messages=messages,
                response=raw,
                scope_id=chunk_scope,
                metadata={"relation": relation, "temperature": 0, "latency_ms": round((time.perf_counter() - _t0) * 1000.0, 2)},
            )
        except Exception as exc:
            trace.log_llm_interaction(
                purpose="lme_candidate_relation_decision_answer_fuse",
                messages=messages,
                response=None,
                scope_id=chunk_scope,
                metadata={"relation": relation, "temperature": 0, "latency_ms": round((time.perf_counter() - _t0) * 1000.0, 2)},
                error=str(exc),
            )
            logger.warning("LME answer fuse failed: %s", exc)
            return f"{current_memory}\n{new_fact}".strip()
        text = raw[0] if isinstance(raw, (list, tuple)) and raw else raw
        text = str(text or "").strip()
        return text or f"{current_memory}\n{new_fact}".strip()

