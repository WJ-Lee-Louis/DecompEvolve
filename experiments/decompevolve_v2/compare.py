"""Paired comparisons on identical test IDs plus the full arm's exposure funnel."""

import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path

from experiments.decompevolve.curriculum import read_log
from scripts.summarize_budget import summarize


def paired(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("incomplete paired predictions")
    wins = sum(b[i] and not a[i] for i in a)
    losses = sum(a[i] and not b[i] for i in a)
    n = wins + losses
    p = min(1, 2 * sum(comb(n, j) for j in range(min(wins, losses) + 1)) / 2**n)
    return {
        "n": len(a),
        "wins": wins,
        "losses": losses,
        "ties": len(a) - n,
        "delta": (wins - losses) / len(a),
        "exact_two_sided_mcnemar": p,
    }


def funnel(path):
    parents, children = {}, {}
    for e in read_log(path / "exposures.jsonl"):
        key = (e["iteration"], e["probe"])
        (parents if e["role"] == "parent" else children)[key] = e
    decisions = list(read_log(path / "synthesis_decisions.jsonl"))
    batch_count = len({r["iteration"] for r in read_log(path / "pool_batches.jsonl")})
    probes = {k[1] for k in parents}
    accepted = len(list(read_log(path / "synthetic.jsonl")))
    return {
        "attempt_decisions": len(decisions),
        "accepted": accepted,
        "completed_or_scheduled_batches": batch_count,
        "distinct_exposed": len(probes),
        "unexposed": accepted - len(probes),
        "reexposures": len(parents) - len(probes),
        "parent_exposures": len(parents),
        "parent_probe_wrong": sum(not e["correct"] for e in parents.values()),
        "batch_skipped": sum(e["batch_score"] == e["size"] for e in parents.values()),
        "child_evaluated": len(children),
        "probe_repaired": sum(
            not parents[k]["correct"] and e["correct"] for k, e in children.items()
        ),
        "batch_improved": sum(
            e["batch_score"] > parents[k]["batch_score"] for k, e in children.items()
        ),
        "rejection_reasons": dict(
            Counter(e["reason"] for e in decisions if "reason" in e)
        ),
    }


def compare(paths):
    reference = None
    arms = {}
    costs = {}
    diagnoses = {}
    exposure = {}
    for path in paths:
        m = json.loads((path / "manifest.json").read_text())
        condition = m.pop("condition")
        if (
            m.get("method") != "DecompEvolveV2"
            or m.get("measurement_protocol") != 1
            or condition in arms
        ):
            raise ValueError("expected unique V2 arms")
        if reference is not None and reference != m:
            raise ValueError("use matched seed, budget, split, code and settings")
        reference = m
        selection = path / "final_selection.json"
        test = path / "test"
        if selection.exists():
            test = path / json.loads(selection.read_text())["selected_test_dir"]
        elif (path / "finalists").exists():
            raise ValueError("validation finalist testing is still in progress")
        summary = json.loads((test / "summary.json").read_text())
        answers = list(read_log(test / "predictions.jsonl"))
        ids = m["split_ids"]["test"]
        if (
            not summary["completed"]
            or len(answers) != len(ids)
            or {r["index"] for r in answers} != set(ids)
        ):
            raise ValueError("test incomplete")
        arms[condition] = {r["index"]: r["correct"] for r in answers}
        costs[condition] = summarize(path)["roles"]
        diagnoses[condition] = dict(
            Counter(
                r["diagnosis"]["status"] for r in read_log(path / "diagnoses.jsonl")
            )
        )

        if condition in ("full", "full-once"):
            exposure[condition] = funnel(path)
    if set(arms) != {"full"} and not {"diagnosis-only", "full"} <= arms.keys():
        raise ValueError("use full alone, or matched full and diagnosis-only runs")
    return {
        "seed": reference["seed"],
        "test_correct": {k: sum(v.values()) for k, v in arms.items()},
        "diagnosis": paired(arms["reflection-only"], arms["diagnosis-only"])
        if "reflection-only" in arms
        else None,
        "synthesis": paired(arms["diagnosis-only"], arms["full"]) if "diagnosis-only" in arms else None,
        "exposure": exposure,
        "costs": costs,
        "diagnosis_records": diagnoses,
        "persistent_vs_once": paired(arms["full-once"], arms["full"])
        if "full-once" in arms
        else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    print(json.dumps(compare(parser.parse_args().run_dirs), indent=2))
