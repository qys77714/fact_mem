"""
Evaluate StartLux-Decision-4B (TypeSafe /v1/systemone server) on data/test_relation.jsonl
for the five-way relation classification (IND/EQV/OSN/NSO/CON).
Same metrics as eval_relation_test.py, so results compare directly with the gemma4-26B baseline.

    uv run --no-sync python script/eval_relation_startlux.py --variant both
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "test_relation.jsonl"
BASELINE_PATH = ROOT / "data" / "test_relation_predictions.jsonl"
LABELS = ["IND", "EQV", "OSN", "NSO", "CON"]

CRITERIA = {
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

BASIC_INSTRUCTIONS = "What is the relation between OLD FACT and NEW FACT, two facts about the same user?"

DETAILED_INSTRUCTIONS = (
    "What is the relation between OLD FACT and NEW FACT, two facts about the same user? "
    "Decide step by step: (1) identify the aligned entity and attribute in each fact; if they are about "
    "different entities or different attributes, it is IND. (2) Same entity and attribute with incompatible "
    "values is CON; the attribute must be single-valued (multi-valued facts such as having several children "
    "cannot contradict), and changes explainable by time (moving, switching jobs, new preferences) still count "
    "as CON. (3) Mutual entailment is EQV. (4) Only NEW entails OLD is OSN. (5) Only OLD entails NEW is NSO. "
    "(6) Otherwise IND. Use OSN/NSO only for strict entailment, never for loose association or plausible "
    "implication; when in doubt choose IND."
)

VARIANTS = {"basic": BASIC_INSTRUCTIONS, "detailed": DETAILED_INSTRUCTIONS}


def classify(url: str, old: str, new: str, instructions: str) -> tuple[str, dict, float]:
    body = {
        "state": {"OLD FACT": old, "NEW FACT": new},
        "questions": {"relation": {"type": "choice", "instructions": instructions, "criteria": CRITERIA}},
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=60) as r:
        resp = json.loads(r.read())
    ans = resp["answers"]["relation"]
    return ans["choice"], ans["probabilities"], time.time() - t


def metrics(rows: list[dict]) -> dict:
    out = {"n": len(rows), "accuracy": sum(r["pred"] == r["true"] for r in rows) / len(rows), "per_class": {}}
    f1s = []
    for c in LABELS:
        tp = sum(r["pred"] == c and r["true"] == c for r in rows)
        fp = sum(r["pred"] == c and r["true"] != c for r in rows)
        fn = sum(r["pred"] != c and r["true"] == c for r in rows)
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * rc / (p + rc) if p + rc else 0.0
        f1s.append(f)
        out["per_class"][c] = {"precision": p, "recall": rc, "f1": f}
    out["macro_f1"] = sum(f1s) / len(f1s)
    out["confusion"] = {t: {p: sum(r["true"] == t and r["pred"] == p for r in rows) for p in LABELS} for t in LABELS}
    return out


def report(name: str, m: dict) -> None:
    print(f"\n=== {name}: acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  (n={m['n']})")
    for c in LABELS:
        pc = m["per_class"][c]
        print(f"  {c}  P {pc['precision']:.3f}  R {pc['recall']:.3f}  F1 {pc['f1']:.3f}")
    print("  confusion (row=true, col=pred): " + " ".join(f"{p:>4}" for p in LABELS))
    for t in LABELS:
        print(f"  {t:>31}  " + " ".join(f"{m['confusion'][t][p]:>4}" for p in LABELS))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8091/v1/systemone")
    ap.add_argument("--variant", choices=["basic", "detailed", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "relation_startlux"))
    a = ap.parse_args()

    samples = [json.loads(l) for l in open(DATA_PATH)][: a.limit]
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if BASELINE_PATH.exists() and a.limit is None:
        report("baseline gemma4-26B (LLM, RD_0 template)", metrics([json.loads(l) for l in open(BASELINE_PATH)]))

    summary = {}
    for v in (["basic", "detailed"] if a.variant == "both" else [a.variant]):
        rows, lat = [], []
        for s in samples:
            pred, probs, dt = classify(a.url, s["old"], s["new"], VARIANTS[v])
            lat.append(dt)
            rows.append({"old": s["old"], "new": s["new"], "true": s["relation"], "pred": pred, "probs": probs})
        m = metrics(rows)
        lat.sort()
        m["latency_ms"] = {"mean": 1000 * sum(lat) / len(lat), "p50": 1000 * lat[len(lat) // 2],
                           "p95": 1000 * lat[int(len(lat) * 0.95)]}
        report(f"StartLux-Decision-4B [{v}]", m)
        print(f"  latency ms: mean {m['latency_ms']['mean']:.1f}  p50 {m['latency_ms']['p50']:.1f}  "
              f"p95 {m['latency_ms']['p95']:.1f}")
        with open(out_dir / f"predictions_{v}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[v] = m
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
