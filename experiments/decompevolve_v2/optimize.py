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

from . import policy

CONFIG = "experiments/api_baseline/configs/optimind_nano.json"


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def search(path, spec, train, val, checkpoint, deadline):
    state = path / "optimizer"
    state.mkdir(exist_ok=True)
    saved = (state / "gepa_state.bin").is_file()
    task = spec["task"]
    parallelism = spec["parallelism"]
    reserve_seconds = (
        (2 * ceil(3 / parallelism) + ceil(len(val) / parallelism))
        * task["timeout_seconds"]
        + 4 * 60
        + spec["author"]["timeout_seconds"]
        + 120
    )

    def time_short():
        return deadline is not None and monotonic() + reserve_seconds > deadline

    if time_short():
        return evaluate.PAUSED
    paused = False
    failure = None
    with ExitStack() as stack:
        client = stack.enter_context(providers.create_client(task))
        critic = stack.enter_context(providers.create_client(spec["reflection"]))
        writer = stack.enter_context(providers.create_client(spec["author"]))

        def aux(prompt, purpose):
            nonlocal failure
            config = spec["reflection"]
            try:
                text, usage = providers.reflect(critic, config, prompt)
            except RuntimeError as exc:
                common.append_log(
                    path / "reflections.jsonl",
                    {"purpose": purpose, "status": "error", "error": str(exc)},
                )
                if not isinstance(exc, providers.ReflectionLimit):
                    failure = exc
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
                except RuntimeError:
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

        def stop(state):
            nonlocal paused
            if failure or adapter.calls + 6 + len(val) > spec["max_metric_calls"]:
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
    if failure:
        raise failure
    if paused:
        return evaluate.PAUSED
    write_json(
        path / "optimization.json",
        dict(result.to_dict(), task_api_calls_logged=adapter.calls),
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
    task = common.read_config(CONFIG)
    if task["model"] != "gpt-5.4-nano" or task["provider"] != "openai":
        parser.error("V2 requires the nano configuration")
    modules = [
        Path(__file__),
        Path(policy.__file__),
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
        "reflection": dict(task, timeout_seconds=60, max_output_tokens=8192),
        "synthesis_protocol": "author_self_check",
        "author": dict(task, model=args.author_model, timeout_seconds=180, max_output_tokens=16384),
        "author_token_budget": args.author_token_budget,
        "max_metric_calls": args.max_metric_calls,
        "split_manifest": split_manifest,
        "split_ids": splits,
        "seed_prompt": evaluation.optimind_solving_instructions(
            (ROOT / task["prompt_file"]).read_text()
        ),
        "versions": {p: version(p) for p in ("gepa", "numpy")},
        "code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in modules},
    }
    if args.dry_run:
        print(
            json.dumps(
                {
                    k: spec[k]
                    for k in (
                        "method",
                        "condition",
                        "max_metric_calls",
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
    if not (path / "best_prompt.txt").exists():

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
            "--config", CONFIG, "--split", "test", "--prompt-file", str(prompt_file),
            "--parallelism", str(spec["parallelism"]), "--run-dir", str(test),
        ]
        if (test / "manifest.json").exists():
            opts.append("--resume")
        status = evaluate.main(opts, checkpoint=checkpoint, deadline=deadline)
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
