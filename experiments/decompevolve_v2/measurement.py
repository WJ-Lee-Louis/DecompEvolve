"""Post-search paired transfer experiment. No audit item is supplied to GEPA."""

import argparse
import hashlib
import json
import random
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from benchmark_support.data import digest, load_experiment_dataset
from benchmark_support.environment import load_environment
from experiments.api_baseline import providers
from experiments.decompevolve.curriculum import read_log
from experiments.gepa.optimize import COMPONENT, OptiMindAdapter, append_log

from . import policy
from .optimize import write_json

ARMS = ("raw_original", "diag_original", "raw_synthetic", "diag_synthetic")
CONTRASTS = {
    "diagnosis_original": ("diag_original", "raw_original"),
    "diagnosis_synthetic": ("diag_synthetic", "raw_synthetic"),
    "synthesis_with_diagnosis": ("diag_synthetic", "diag_original"),
    "synthesis_without_feedback_diagnosis": ("raw_synthetic", "raw_original"),
}


def local_summary(cases):
    valid = [r for r in cases if r["status"] == "scored"]
    result = {}
    for name, (left, right) in {
        **CONTRASTS,
        **{a + "_vs_parent": (a, "parent") for a in ARMS},
    }.items():
        diffs = [int(c["scores"][left]) - int(c["scores"][right]) for c in valid]
        result[name] = {
            "wins": diffs.count(1),
            "losses": diffs.count(-1),
            "ties": diffs.count(0),
            "delta": sum(diffs) / len(diffs) if diffs else None,
        }
    interaction = [
        int(c["scores"]["diag_synthetic"])
        - int(c["scores"]["raw_synthetic"])
        - int(c["scores"]["diag_original"])
        + int(c["scores"]["raw_original"])
        for c in valid
    ]
    return {
        "selected": len(cases),
        "scored": len(valid),
        "contrasts": result,
        "interaction": sum(interaction) / len(interaction) if interaction else None,
        "excluded": [
            (r["source"], r["reason"]) for r in cases if r["status"] != "scored"
        ],
    }


def arm_examples(anchor, slot, raw_a, annotated_a):
    result = {}
    for arm in ARMS:
        diag = arm.startswith("diag_")
        synthetic = arm.endswith("_synthetic")
        batch = list(anchor["annotated" if diag else "raw"])
        if synthetic:
            batch[slot] = annotated_a if diag else raw_a
        result[arm] = [
            r
            for i, r in enumerate(batch)
            if r is not None
            and (not diag or i not in anchor["conflicts"] or (synthetic and i == slot))
        ]
    return result


class Audit:
    def __init__(self, path, spec, task_client, critic, writer, checkpoint):
        self.path = path
        self.spec = spec
        self.task_client = task_client
        self.critic = critic
        self.checkpoint = checkpoint
        self.cache = {r["key"]: r for r in read_log(path / "calls.jsonl")}
        self.author = policy.Author(
            path,
            lambda p: providers.reflect(writer, spec["author"], p),
            spec["audit_author_token_budget"],
            checkpoint,
        )

    def call(self, key, role, fn, prompt=None):
        if key not in self.cache:
            reservation = {
                "key": key,
                "role": role,
                "value": None,
                "usage": None,
                "status": "reserved",
                "input": prompt,
            }
            append_log(self.path / "calls.jsonl", reservation)
            self.cache[key] = reservation
            if self.checkpoint:
                self.checkpoint()
            try:
                value, usage = fn()
            except providers.ReflectionLimit:
                value, usage = None, None
            event = {
                "key": key,
                "role": role,
                "value": value,
                "usage": usage,
                "status": "finished",
                "input": prompt,
            }
            append_log(self.path / "calls.jsonl", event)
            self.cache[key] = event
            if self.checkpoint:
                self.checkpoint()
        if self.cache[key]["value"] is None:
            raise ValueError(role + " exceeded its limit")
        return self.cache[key]["value"]

    def solve(self, key, row, prompt):
        def execute():
            record = providers.evaluate_wave(
                self.task_client, [row], self.spec["task"], prompt
            )[0]
            return {
                k: v for k, v in record.items() if k not in ("response", "usage")
            }, record.get("usage")

        r = self.call(key, "audit_task", execute)
        if r["status"] == "api_error":
            raise ValueError("API error in paired task")
        return r

    def reflect(self, key, role, prompt):
        config = self.spec["reflection"]
        if role == "audit_diagnosis":
            config = self.spec.get("diagnosis", config)
        return self.call(
            key,
            role,
            lambda: providers.reflect(self.critic, config, prompt),
            prompt=prompt,
        )

    def feedback(self, key, row, parent):
        attempt = self.solve(key, row, parent[COMPONENT])
        attempt["split"] = "train"
        raw = OptiMindAdapter.make_reflective_dataset(
            None,
            parent,
            SimpleNamespace(trajectories=[attempt], scores=[int(attempt["correct"])]),
            [COMPONENT],
        )[COMPONENT][0]
        annotated = dict(raw)
        if not attempt["correct"]:
            d = policy.diagnosis(
                attempt,
                lambda p: self.reflect(key + ":diagnosis", "audit_diagnosis", p),
            )
            if d["status"] == "label_conflict":
                annotated = None
            elif d["status"] not in policy.DIAGNOSIS_FAILURES:
                annotated["Feedback"] += "\nDiagnosis: " + json.dumps(d)
        return raw, annotated, attempt["correct"]

    def measure(self, anchor, train, seen):
        source = train[anchor["source"]]
        sid = str(source["index"])
        proof = {k: anchor[k] for k in ("source_response", "source_reference")}

        def variant(label):
            q, cert = self.author.generate(
                sid + ":" + label,
                source,
                anchor["diagnosis"],
                seen,
                proof,
                variant_tag=f"{sid}-{label}",
            )
            seen.add(" ".join(q.lower().split()))
            return {"index": -1, "question": q, "answer": cert["answer"]}, cert

        if "actual" in anchor:
            a, ca = anchor["actual"]["row"], anchor["actual"]["certificate"]
        else:
            a, ca = variant("A")
        b, cb = variant("B")
        if ca["answer"] == cb["answer"]:
            raise ValueError("A and B share the label")
        if "actual" in anchor:
            prompts = anchor["prompts"]
            scores = self.score_prompts(sid, b, prompts)
            return {
                "status": "scored",
                "source": source["index"],
                "a": a,
                "b": b,
                "certificates": [ca, cb],
                "iteration": anchor["iteration"],
                "child_proposed": anchor["child_proposed"],
                "prompts": prompts,
                "scores": scores,
            }

        parent = anchor["parent"]
        slot = (anchor["position"] + 1) % len(anchor["indices"])
        matched = sorted(
            i
            for i, r in train.items()
            if i not in anchor["indices"] and r["difficulty"] == source["difficulty"]
        )
        if not matched:
            raise ValueError("no distinct original at this difficulty")
        control = random.Random(f"{self.spec['seed']}:{sid}:control").choice(matched)
        raw_o, diag_o, _ = self.feedback(sid + ":control", train[control], parent)
        raw_a, diag_a, correct_a = self.feedback(sid + ":A", a, parent)
        anchor = dict(
            anchor,
            raw=list(anchor["raw"]),
            annotated=list(anchor["annotated"]),
            conflicts=[i for i in anchor["conflicts"] if i != slot],
        )
        anchor["raw"][slot] = raw_o
        anchor["annotated"][slot] = diag_o
        if diag_o is None:
            anchor["conflicts"].append(slot)
        batches = arm_examples(anchor, slot, raw_a, diag_a)
        prompts = {"parent": parent[COMPONENT]}
        for arm, examples in batches.items():
            prompts[arm] = self.reflect(
                sid + ":mutation:" + arm,
                "audit_mutation",
                policy.message(
                    policy.MUTATE, {"parent": parent, "examples": {COMPONENT: examples}}
                ),
            ).strip()
        # Freeze all children before any B scores. Identical instructions share one observation.
        scores = self.score_prompts(sid, b, prompts)
        return {
            "status": "scored",
            "source": source["index"],
            "comparison_original": control,
            "a": a,
            "b": b,
            "certificates": [ca, cb],
            "parent_correct_a": correct_a,
            "prompts": prompts,
            "scores": scores,
        }

    def score_prompts(self, sid, b, prompts):
        scores = {}
        for arm, prompt in prompts.items():
            key = hashlib.sha256(prompt.encode()).hexdigest()
            scores[arm] = self.solve(sid + ":B:" + key, b, prompt)["correct"]
        return scores


def actual_sources(path):
    probes = {p["row"]["index"]: p for p in read_log(path / "synthetic.jsonl")}
    exposures = {}
    for e in read_log(path / "exposures.jsonl"):
        exposures.setdefault((e["iteration"], e["probe"]), {})[e["role"]] = e[
            "instructions"
        ]
    evidence = {}
    for event in read_log(path / "diagnoses.jsonl"):
        if "source_response" in event:
            src = event["index"]
            evidence[policy.source_target(src, event["source_response"])] = event
            # Historical runs identified targets by their two literal quotations.
            d = event["diagnosis"]
            legacy = hashlib.sha256(json.dumps([src, d["condition"], d["evidence"]]).encode()).hexdigest()
            evidence.setdefault(legacy, event)
    anchors = {}
    for (iteration, idx), pair in sorted(exposures.items()):
        p = probes[idx]
        src = p["source"]
        if src in anchors:
            continue
        d = p["diagnosis"]
        event = evidence[p["target"]]
        anchors[src] = dict(
            event,
            source=src,
            actual=p,
            diagnosis=d,
            iteration=iteration,
            child_proposed="child" in pair,
            prompts={
                "parent": pair["parent"],
                "child": pair.get("child", pair["parent"]),
            },
        )
    return anchors


def run(path, limit=12, author_budget=300000, checkpoint=None):
    if not 1 <= limit <= 34 or author_budget <= 0:
        raise ValueError("invalid audit budget")
    spec = json.loads((path / "manifest.json").read_text())
    actual = spec.get("condition") in ("full", "full-once")
    if spec.get("method") != "DecompEvolveV2" or not (
        actual or spec.get("condition") == "diagnosis-only"
    ):
        raise ValueError("use diagnosis-only or a synthesis run")
    if spec.get("synthesis_protocol") != "author_self_check":
        raise ValueError("use the original V2 revision to audit a two-stage run")
    if spec.get("measurement_protocol") != 1:
        raise ValueError("run did not record paired evidence")
    if not (path / "optimization.json").is_file():
        raise ValueError("freeze search before measurement")
    rows, splits, split = load_experiment_dataset("industryor_optimind")
    if split != spec["split_manifest"] or splits != spec["split_ids"]:
        raise ValueError("split mismatch")
    train = {r["index"]: r for r in rows if r["index"] in splits["train"]}
    anchors = {}
    for e in read_log(path / "measurement_sources.jsonl"):
        if e["source"] not in train or not set(e["indices"]) <= train.keys():
            raise ValueError("non-train evidence")
        anchors.setdefault(e["source"], e)
    if actual:
        anchors = actual_sources(path)
    ordered = sorted(anchors)
    random.Random(f"{spec['seed']}:paired-transfer-v1").shuffle(ordered)
    selected = [anchors[k] for k in ordered[:limit]]
    dest = path / "transfer_audit"
    dest.mkdir(exist_ok=True)
    signature = {
        "protocol": 1,
        "code_sha256": digest(__file__),
        "limit": limit,
        "author_budget": author_budget,
        "seed": spec["seed"],
        "anchors": hashlib.sha256(
            json.dumps(selected, sort_keys=True).encode()
        ).hexdigest(),
    }
    manifest = dest / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != signature:
        raise ValueError("audit configuration changed")
    write_json(manifest, signature)
    cases = {r["source"]: r for r in read_log(dest / "cases.jsonl")}
    originals = {" ".join(r["question"].lower().split()) for r in train.values()}
    if selected:
        load_environment()
        with ExitStack() as stack:
            clients = [
                stack.enter_context(providers.create_client(spec[k]))
                for k in ("task", "reflection", "author")
            ]
            audit = Audit(
                dest,
                dict(spec, audit_author_token_budget=author_budget),
                *clients,
                checkpoint,
            )
            seen = set(originals)
            history = list(read_log(path / "synthetic.jsonl"))
            seen.update(" ".join(p["row"]["question"].lower().split()) for p in history)
            for anchor in selected:
                sid = anchor["source"]
                if sid not in cases:
                    try:
                        result = audit.measure(anchor, train, seen.copy())
                    except (
                        ValueError,
                        KeyError,
                        TypeError,
                        OverflowError,
                        providers.ReflectionLimit,
                    ) as exc:
                        result = {
                            "source": sid,
                            "status": "excluded",
                            "reason": str(exc),
                        }
                    append_log(dest / "cases.jsonl", result)
                    cases[sid] = result
                    if checkpoint:
                        checkpoint()
                r = cases[sid]
                if r["status"] == "scored":
                    seen.update(
                        " ".join(r[k]["question"].lower().split()) for k in ("a", "b")
                    )
    if actual:
        scored = [r for r in cases.values() if r["status"] == "scored"]
        diff = [int(r["scores"]["child"]) - int(r["scores"]["parent"]) for r in scored]
        report = {
            "selected": len(cases),
            "scored": len(diff),
            "wins": diff.count(1),
            "losses": diff.count(-1),
            "ties": diff.count(0),
            "child_proposed": sum(r["child_proposed"] for r in scored),
            "excluded": [
                (r["source"], r["reason"])
                for r in cases.values()
                if r["status"] != "scored"
            ],
        }
    else:
        report = local_summary(list(cases.values()))
    report.update(eligible_sources=len(anchors), limit=limit)
    report["audit_cost"] = {}
    for filename, keyfield, rolefield in (
        ("calls.jsonl", "key", "role"),
        ("authoring.jsonl", "attempt_id", "role"),
    ):
        records = {r[keyfield]: r for r in read_log(dest / filename)}
        for r in records.values():
            role = r[rolefield]
            counts = report["audit_cost"].setdefault(
                role, {"attempts": 0, "reported_tokens": 0, "missing_usage": 0}
            )
            counts["attempts"] += 1
            usage = (r.get("usage") or {}).get("total_tokens")
            counts["reported_tokens"] += usage or 0
            counts["missing_usage"] += int(usage is None)
    write_json(dest / "summary.json", report)
    if checkpoint:
        checkpoint()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--author-budget", type=int, default=300000)
    args = parser.parse_args()
    print(json.dumps(run(args.run_dir, args.limit, args.author_budget), indent=2))
