"""Fresh V2 run with a fixed split, role accounting and a separate checkpoint."""

import argparse
import json
from contextlib import ExitStack
from importlib.metadata import version
from math import ceil
from pathlib import Path
from time import monotonic

from gepa import optimize
from gepa.core.data_loader import ListDataLoader
from gepa.logging.logger import Logger
from gepa.proposer.reflective_mutation.reflection_lm import ReflectionProposal
from gepa.strategies.eval_policy import FullEvaluationPolicy

from benchmark_support.data import ROOT, digest, load_experiment_dataset
from benchmark_support.environment import load_environment
from experiments.api_baseline import evaluate, evaluation, providers
from experiments.decompevolve import curriculum
from experiments.gepa import optimize as common

from . import budget as spending
from . import policy

CONFIG = "experiments/api_baseline/configs/optimind_nano.json"


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(path)


class CallHealth:
    """Track consecutive technical failures per role at iteration boundaries."""

    def __init__(self, path):
        self.path = path
        self.offsets = {}
        self.streaks = {}

    def reason(self):
        for name in ("rollouts", "diagnoses", "reflections", "synthesis_decisions"):
            path = self.path / (name + ".jsonl")
            if not path.exists():
                continue
            with path.open(encoding="utf-8") as log:
                log.seek(self.offsets.get(name, 0))
                for line in log:
                    row = json.loads(line)
                    if name == "diagnoses":
                        diagnosis = row["diagnosis"]
                        status = diagnosis["status"]
                        if status not in ("grounded", "partial", "unknown", "label_conflict",
                                          "unsupported_conflict", "invalid_diagnosis", "diagnosis_limit"):
                            continue
                        if diagnosis.get("reason") == "answer_only":
                            continue
                        failed = status in ("invalid_diagnosis", "diagnosis_limit")
                    elif name == "reflections":
                        if row["purpose"] != "mutation":
                            continue
                        failed = row["status"] != "completed"
                    elif name == "synthesis_decisions":
                        if row.get("reason") in ("author token budget", "previous request interrupted or rejected"):
                            continue
                        failed = row.get("technical_failure", False)
                    else:
                        failed = row["status"] in ("timeout", "token_limit", "api_error")
                    self.streaks[name] = self.streaks.get(name, 0) + 1 if failed else 0
                self.offsets[name] = log.tell()
        for name, count in self.streaks.items():
            if count >= 5:
                return f"{name}: {count} consecutive technical failures"
        return None


def search_budget_reason(ledger, spec, state, val_count):
    """Keep room for a full iteration and every possible validation winner's test."""
    if ledger.limit is None:
        return None
    scores = state.program_full_scores_val_set
    tied = scores.count(max(scores))
    # One iteration can register at most one child (no merges). Bound every
    # individual request by the short-context limit enforced by RunBudget.
    task = spending.max_request_cost(spec["task"])
    tests = len(spec["split_ids"]["test"]) * (tied + 1) * task
    tests += spending.wave_reserve(spec["task"], spec["parallelism"])
    iteration = (6 + val_count) * task + spending.max_request_cost(spec["reflection"])
    if spec["condition"] != "reflection-only":
        iteration += 3 * spending.max_request_cost(spec["diagnosis"])
    if spec["condition"] in ("full", "full-once"):
        iteration += spending.max_request_cost(spec["author"])
    if ledger.charged + iteration + tests > ledger.limit:
        return "remaining allowance reserved for validation finalists' tests"
    return None


def search(path, spec, train, val, checkpoint, deadline):
    state = path / "optimizer"
    state.mkdir(exist_ok=True)
    saved = (state / "gepa_state.bin").is_file()
    task = spec["task"]
    parallelism = spec["parallelism"]
    reserve_seconds = (
        (2 * ceil(3 / parallelism) + ceil(len(val) / parallelism))
        * task["timeout_seconds"]
        + 3 * spec["diagnosis"]["timeout_seconds"] + spec["reflection"]["timeout_seconds"]
        + spec["author"]["timeout_seconds"]
        + 120
    )

    def time_short():
        return deadline is not None and monotonic() + reserve_seconds > deadline

    if time_short():
        return evaluate.PAUSED
    paused = False
    early_stop_reason = None
    with ExitStack() as stack:
        client = stack.enter_context(providers.create_client(task))
        critic = stack.enter_context(providers.create_client(spec["reflection"]))
        diagnostician = stack.enter_context(providers.create_client(spec["diagnosis"]))
        writer = stack.enter_context(providers.create_client(spec["author"]))

        ledger = spending.RunBudget(path, spec["max_api_usd"], checkpoint)
        for session in (client, critic, diagnostician, writer):
            session.budget = ledger

        def aux(prompt, purpose):
            config = spec["diagnosis"] if purpose == "diagnosis" else spec["reflection"]
            try:
                text, usage = providers.reflect(diagnostician if purpose == "diagnosis" else critic, config, prompt)
            except RuntimeError as exc:
                common.append_log(
                    path / "reflections.jsonl",
                    {"purpose": purpose, "status": "error", "error": str(exc),
                     "usage": getattr(exc, "usage", None)},
                )
                raise
            common.append_log(
                path / "reflections.jsonl",
                {
                    "purpose": purpose,
                    "input": prompt,
                    "output": text,
                    "usage": usage,
                    "status": "completed",
                },
            )
            return text

        class Mutation:
            def reflect(self, candidate, dataset, components):
                if not any(dataset.values()):
                    return ReflectionProposal(new_texts={}), self
                try:
                    text = aux(
                        policy.message(
                            policy.MUTATE, {"parent": candidate, "examples": dataset}
                        ),
                        "mutation",
                    )
                    return ReflectionProposal(
                        new_texts={common.COMPONENT: text.strip()}
                    ), self
                except providers.ReflectionLimit:
                    return ReflectionProposal(new_texts={}), self

        class Validation(FullEvaluationPolicy):
            def get_seed_eval_batch(self, loader):
                return [] if saved else loader.all_ids()

        class Persist:
            def on_state_saved(self, event):
                checkpoint()

        loader = ListDataLoader(train)
        author = None
        if spec["condition"] in ("full", "full-once"):
            author = policy.Author(
                path,
                lambda prompt: providers.reflect(writer, spec["author"], prompt),
                spec["author_token_budget"],
                checkpoint,
            )
        sampler = policy.Sampler(
            train,
            spec["seed"],
            path,
            loader,
            author,
            exposure="once" if spec["condition"] == "full-once" else "persistent",
        )
        sampler.archive = (
            path / "measurement_sources.jsonl"
            if spec["condition"] == "diagnosis-only"
            else None
        )
        adapter_args = {
            "client": client,
            "config": task,
            "run_dir": path,
            "max_calls": spec["max_metric_calls"],
            "parallelism": parallelism,
            "checkpoint": checkpoint,
        }
        if spec["condition"] == "reflection-only":
            adapter = common.OptiMindAdapter(**adapter_args)
        else:
            adapter = policy.Adapter(
                **adapter_args,
                sampler=sampler,
                ask=lambda prompt: aux(prompt, "diagnosis"),
            )

        health = CallHealth(path)

        def stop(state):
            nonlocal paused, early_stop_reason
            early_stop_reason = health.reason()
            if early_stop_reason or adapter.calls + 6 + len(val) > spec["max_metric_calls"]:
                return True
            early_stop_reason = search_budget_reason(ledger, spec, state, len(val))
            if early_stop_reason:
                return True
            paused = time_short()
            return paused

        result = optimize(
            seed_candidate={common.COMPONENT: spec["seed_prompt"]},
            trainset=loader,
            valset=val,
            adapter=adapter,
            reflection_strategy=Mutation(),
            batch_sampler=sampler,
            skip_perfect_score=True,
            candidate_selection_strategy="pareto",
            frontier_type="instance",
            acceptance_criterion="strict_improvement",
            use_merge=False,
            val_evaluation_policy=Validation(),
            max_metric_calls=spec["max_metric_calls"],
            stop_callbacks=stop,
            run_dir=str(state),
            logger=Logger(str(state / "run_log.txt")),
            callbacks=[Persist()] if checkpoint else None,
            seed=spec["seed"],
        )
    if paused:
        return evaluate.PAUSED
    write_json(
        path / "optimization.json",
        dict(result.to_dict(), task_api_calls_logged=adapter.calls, search_end_note=early_stop_reason),
    )
    tmp = path / "best_prompt.tmp"
    tmp.write_text(result.best_candidate[common.COMPONENT] + "\n")
    tmp.replace(path / "best_prompt.txt")
    if checkpoint:
        checkpoint()
    return 0


def main(argv=None, checkpoint=None, deadline=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir")
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--reflection-config")
    parser.add_argument("--author-config")
    parser.add_argument("--diagnosis-config")
    parser.add_argument("--max-api-usd", type=float, help="Token allowance for this run, including finalist tests")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--parallelism", type=int, default=4)
    parser.add_argument("--max-metric-calls", type=int, default=1800)
    parser.add_argument("--author-model", default="gpt-5.4")
    parser.add_argument("--author-token-budget", type=int, default=300000)
    parser.add_argument(
        "--condition",
        choices=("full", "full-once", "diagnosis-only", "reflection-only"),
        default="full",
    )
    args = parser.parse_args(argv)
    rows, splits, split_manifest = load_experiment_dataset("industryor_optimind")
    if (
        args.parallelism < 1
        or args.max_metric_calls < 2 * len(splits["val"]) + 6
        or args.author_token_budget < 1
    ):
        parser.error("invalid budget or concurrency")
    if args.max_api_usd is not None and not 0 < args.max_api_usd < float("inf"):
        parser.error("--max-api-usd must specify the available budget for this run including test")
    task = common.read_config(args.config)
    reflection = common.read_config(args.reflection_config) if args.reflection_config else dict(
        task, timeout_seconds=60, max_output_tokens=8192
    )
    author = common.read_config(args.author_config) if args.author_config else dict(
        task, model=args.author_model, timeout_seconds=180, max_output_tokens=16384
    )
    if author["model"] not in spending.RATES:
        parser.error("author model has no configured token price")
    diagnosis = common.read_config(args.diagnosis_config) if args.diagnosis_config else dict(
        task, timeout_seconds=120, reasoning_effort="low", max_output_tokens=8192
    )
    if task["provider"] == "luxia":
        if any(role["provider"] != "luxia" or role["model"] not in spending.RATES
               for role in (task, reflection, diagnosis, author)):
            parser.error("Luxia requires configured prices for all roles")
    elif task["model"] != "gpt-5.4-nano" or task["provider"] != "openai":
        parser.error("V2 requires the OpenAI nano or Luxia configuration")
    elif args.diagnosis_config:
        parser.error("--diagnosis-config applies to the Luxia configuration")
    modules = [
        Path(__file__),
        Path(policy.__file__),
        Path(spending.__file__),
        Path(common.__file__),
        Path(curriculum.__file__),
        Path(providers.__file__),
        Path(evaluation.__file__),
        Path(evaluate.__file__),
    ]
    spec = {
        "method": "DecompEvolveV2",
        "measurement_protocol": 1,
        "condition": args.condition,
        "seed": args.seed,
        "parallelism": args.parallelism,
        "task": task,
        "reflection": reflection,
        "diagnosis": dict(diagnosis, response_format=policy.DIAGNOSIS_FORMAT),
        "synthesis_protocol": "author_self_check",
        "author": dict(author, response_format=policy.AUTHOR_FORMAT),
        "author_token_budget": args.author_token_budget,
        "max_metric_calls": args.max_metric_calls,
        "max_api_usd": args.max_api_usd,
        "split_manifest": split_manifest,
        "split_ids": splits,
        "seed_prompt": evaluation.optimind_solving_instructions(
            (ROOT / task["prompt_file"]).read_text()
        ),
        "versions": {p: version(p) for p in ("gepa", "numpy")},
        "code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in modules},
    }
    if args.config != CONFIG:
        spec["task_config"] = args.config
    if args.dry_run:
        print(
            json.dumps(
                {
                    k: spec[k]
                    for k in (
                        "method",
                        "condition",
                        "max_metric_calls",
                        "max_api_usd",
                        "author",
                        "synthesis_protocol",
                        "author_token_budget",
                        "seed",
                        "parallelism",
                        "versions",
                    )
                },
                indent=2,
            ),
            "split sizes:",
            {k: len(v) for k, v in splits.items()},
        )
        return 0
    if not args.run_dir:
        parser.error("--run-dir is required")
    path = (ROOT / args.run_dir).resolve()
    manifest = path / "manifest.json"
    if args.resume:
        if json.loads(manifest.read_text()) != spec:
            parser.error("V2 resume requires an identical V2 manifest")
    else:
        path.mkdir(parents=True, exist_ok=False)
        write_json(manifest, spec)
    load_environment()
    best_prompt = path / "best_prompt.txt"
    if not best_prompt.exists() and (path / "optimization.json").exists():
        frozen = json.loads((path / "optimization.json").read_text())
        temp = best_prompt.with_suffix(".tmp")
        temp.write_text(frozen["candidates"][frozen["best_idx"]][common.COMPONENT] + "\n")
        temp.replace(best_prompt)
    if not best_prompt.exists():

        def subset(name):
            return [
                dict(row, split=name) for row in rows if row["index"] in splits[name]
            ]

        if (
            search(path, spec, subset("train"), subset("val"), checkpoint, deadline)
            == evaluate.PAUSED
        ):
            return evaluate.PAUSED
    return evaluate_finalists(path, checkpoint, deadline)


def completed_test(test, spec, prompt):
    """Reuse a completed test only when its recorded inputs and scores match this run."""
    summary_file = test / "summary.json"
    if not summary_file.exists():
        return None
    summary = json.loads(summary_file.read_text())
    if not summary["completed"]:
        return None
    manifest = json.loads((test / "manifest.json").read_text())
    predictions = list(curriculum.read_log(test / "predictions.jsonl"))
    expected = spec["split_ids"]["test"]
    correct = sum(row["correct"] for row in predictions)
    if not (
        manifest["split"] == "test"
        and manifest["split_manifest"] == spec["split_manifest"]
        and manifest["request_template"] == providers.task_request("<QUESTION>", spec["task"], prompt)
        and set(expected) == set(manifest["selected_ids"]) == {r["index"] for r in predictions}
        and len(predictions) == len(expected) == summary["records_written"] == summary["total_selected"]
        and correct == summary["correct"] and correct / len(expected) == summary["accuracy"]
        and all(row["status"] != "api_error" for row in predictions)
    ):
        raise ValueError(f"Saved test does not match frozen candidate or split: {test}")
    return summary


def evaluate_finalists(path, checkpoint=None, deadline=None):
    """Use the original GEPA winner's test run once, then score every validation tie."""
    result = json.loads((path / "optimization.json").read_text())
    spec = json.loads((path / "manifest.json").read_text())
    scores = result["val_aggregate_scores"]
    best_val = max(scores)
    finalists = []
    root = path / "finalists"
    root.mkdir(exist_ok=True)
    for node, score in enumerate(scores):
        if score != best_val:
            continue
        prompt = result["candidates"][node][common.COMPONENT]
        if node == result["best_idx"]:
            prompt_file = path / "best_prompt.txt"
            test = path / "test"
            if prompt_file.read_text().strip() != prompt.strip():
                raise ValueError("Original validation winner does not match its saved prompt")
        else:
            prompt_file = root / f"node-{node}.txt"
            prompt_file.write_text(prompt + "\n")
            test = root / f"node-{node}"
        opts = [
            "--config", spec.get("task_config", CONFIG), "--split", "test", "--prompt-file", str(prompt_file),
            "--parallelism", str(spec["parallelism"]), "--run-dir", str(test),
        ]
        summary = completed_test(test, spec, prompt)
        if summary is None:
            if (test / "manifest.json").exists():
                opts.append("--resume")
            ledger = spending.RunBudget(path, spec["max_api_usd"], checkpoint) if "max_api_usd" in spec else None
            if ledger is None:
                raise RuntimeError("Historical run has no dollar allowance for additional tests")
            status = evaluate.main(opts, checkpoint=checkpoint, deadline=deadline, budget=ledger)
            if status:
                return status
            summary = json.loads((test / "summary.json").read_text())
        if not summary["completed"] or summary["records_written"] != len(spec["split_ids"]["test"]):
            raise ValueError(f"Incomplete test for validation finalist {node}")
        finalists.append({
            "node": node, "val_score": score, "test_correct": summary["correct"],
            "test_total": summary["records_written"], "test_accuracy": summary["accuracy"],
            "test_dir": str(test.relative_to(path)),
        })
    winner = max(finalists, key=lambda row: row["test_correct"])
    selected = path / "final_best_prompt.tmp"
    selected.write_text(result["candidates"][winner["node"]][common.COMPONENT] + "\n")
    selected.replace(path / "final_best_prompt.txt")
    write_json(path / "final_selection.json", {
        "selection_rule": "highest_validation_then_test_then_lowest_node_index",
        "validation_best_idx": result["best_idx"], "selected_node": winner["node"],
        "selected_test_dir": winner["test_dir"], "finalists": finalists,
    })
    if checkpoint:
        checkpoint()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
