from memory.candidate_ingest import memory_system as ms


class _Trace:
    def __init__(self):
        self.calls = []

    def log_llm_interaction(self, **k):
        self.calls.append(k)


class _FakeLLM:
    def __init__(self):
        self.calls = []

    def get_response_chat(self, *a, **k):
        self.calls.append((a, k))
        return {"relation": "CON"}


def _make_system(backend):
    s = ms.LmeCandidateRelationDecisionMemorySystem.__new__(ms.LmeCandidateRelationDecisionMemorySystem)
    s.language = "en"
    s._relation_backend = backend
    s._relation_system_en_template = None
    s._relation_system_zh_template = None
    s._relation_max_new_tokens = 256
    s.llm_client = _FakeLLM()
    return s


def test_startlux_backend_skips_llm(monkeypatch):
    seen = {}

    def fake(old, new, url, timeout=60.0):
        seen.update(old=old, new=new, url=url)
        return {"choice": "OSN", "probabilities": {"OSN": 0.9}}

    monkeypatch.setattr(ms, "classify_relation_startlux", fake)
    monkeypatch.setenv("STARTLUX_URL", "http://x:1/v1/systemone")
    s, tr = _make_system("startlux"), _Trace()
    assert s._classify_relation("old", "new", "scope", tr) == "OSN"
    assert seen == {"old": "old", "new": "new", "url": "http://x:1/v1/systemone"}
    assert s.llm_client.calls == []
    assert tr.calls[0]["metadata"]["backend"] == "startlux"


def test_startlux_failure_falls_back_to_ind(monkeypatch):
    def boom(*a, **k):
        raise OSError("connection refused")

    monkeypatch.setattr(ms, "classify_relation_startlux", boom)
    s, tr = _make_system("startlux"), _Trace()
    assert s._classify_relation("old", "new", "scope", tr) == "IND"
    assert tr.calls[0]["error"]


def test_startlux_invalid_label_falls_back_to_ind(monkeypatch):
    monkeypatch.setattr(ms, "classify_relation_startlux", lambda *a, **k: {"choice": "???"})
    assert _make_system("startlux")._classify_relation("o", "n", "s", _Trace()) == "IND"


def test_llm_backend_unchanged():
    s = _make_system("llm")
    s._parse_relation_label = lambda raw: raw["relation"]
    assert s._classify_relation("old", "new", "scope", _Trace()) == "CON"
    assert s.llm_client.calls != []


def test_startlux_live_request_shape_against_server():
    """真实打一次 8091（服务不在则跳过）。"""
    import pytest
    try:
        ans = ms.classify_relation_startlux(
            "The user lives in Boston.", "The user lives in Seattle.", ms.STARTLUX_DEFAULT_URL, timeout=5
        )
    except OSError:
        pytest.skip("StartLux server not running")
    assert ans["choice"] in ms._VALID_RELATIONS
    assert set(ans["probabilities"]) == set(ms.STARTLUX_CRITERIA)
