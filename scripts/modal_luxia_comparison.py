"""Run the matched OptiMind baseline, GEPA, and V2 on Luxia.

Every role (solver, diagnosis, strategy/reflection, synthesis/author) gets the same generous
ceiling: 65536 output tokens and a 900 second timeout. Planning keys in the configs only
steer stopping rules; each request still reserves its full ceiling in the run's ledger.

    modal run scripts/modal_luxia_comparison.py::pilot --model gpt-5.1 --efforts none,low
    modal run --detach scripts/modal_luxia_comparison.py::launch --run-id luxia-261213b
"""
import json
import re
from pathlib import Path
from time import monotonic

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("decompevolve-luxia-comparison")
volume = modal.Volume.from_name("decompevolve-luxia-results", create_if_missing=True)
secret = modal.Secret.from_name("decompevolve-luxia-261213", required_keys=["LUXIA_API_KEY"])

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_pyproject(str(ROOT / "pyproject.toml"), optional_dependencies=["v2"])
    .env({"PYTHONPATH": "/workspace:/workspace/src", "PYTHONUNBUFFERED": "1"})
)
for directory in ("src", "experiments", "data/industryor_optimind"):
    image = image.add_local_dir(
        ROOT / directory,
        f"/workspace/{directory}",
        ignore=["**/__pycache__/**", "**/.DS_Store", "**/.env", "**/.env.*"],
    )

CONFIG = "experiments/api_baseline/configs/optimind_luxia"
RUN_ID = re.compile(r"[a-zA-Z0-9_-]{1,80}")
SESSION = 86400
MARGIN = 900


def baseline(path, args, deadline, resume, limit):
    from experiments.api_baseline import evaluate
    from experiments.decompevolve_v2 import budget

    path.mkdir(parents=True, exist_ok=True)
    ledger = budget.RunBudget(path, limit, volume.commit)
    for split in ("val", "test"):
        output = path / split
        split_args = args + ["--split", split, "--run-dir", str(output)]
        if (output / "manifest.json").is_file():
            summary = output / "summary.json"
            if summary.is_file():
                saved = json.loads(summary.read_text())
                if saved["completed"] and not saved["status_counts"].get("api_error"):
                    continue
            split_args.append("--resume")
        status = evaluate.main(split_args, checkpoint=volume.commit, deadline=deadline, budget=ledger)
        if status:
            return status
    return 0


@app.function(image=image, secrets=[secret], volumes={"/results": volume},
              timeout=SESSION, cpu=1, memory=2048, retries=0, nonpreemptible=True)
def run(arm: str, run_id: str, max_api_usd: float, metric_calls: int, parallelism: int,
        resume: bool = False):
    from experiments.api_baseline.evaluate import PAUSED
    from experiments.decompevolve_v2 import optimize as v2
    from experiments.gepa import optimize as gepa

    if arm not in ("baseline", "gepa", "v2") or not RUN_ID.fullmatch(run_id):
        raise ValueError("Invalid arm or run ID")
    volume.reload()
    path = Path("/results") / run_id / arm
    deadline = monotonic() + SESSION - MARGIN
    args = ["--config", f"{CONFIG}.json", "--parallelism", str(parallelism)]
    print(f"Running {arm} at {path} (allowance ${max_api_usd})", flush=True)
    try:
        if arm == "baseline":
            status = baseline(path, args, deadline, resume, max_api_usd)
        else:
            args.extend([
                "--run-dir", str(path), "--seed", "42", "--max-metric-calls", str(metric_calls),
                "--reflection-config", f"{CONFIG}_reflection.json", "--max-api-usd", str(max_api_usd),
            ])
            if resume:
                args.append("--resume")
            if arm == "v2":
                args.extend(["--author-config", f"{CONFIG}_author.json",
                             "--diagnosis-config", f"{CONFIG}_diagnosis.json"])
            status = (gepa.main if arm == "gepa" else v2.main)(args, checkpoint=volume.commit, deadline=deadline)
    finally:
        volume.commit()
    if status == PAUSED:
        call = run.spawn(arm, run_id, max_api_usd, metric_calls, parallelism, True)
        print(f"Checkpoint saved; continuing {arm} in {call.object_id}", flush=True)
        return f"continued:{call.object_id}"
    if status:
        raise RuntimeError(f"{arm} stopped with status {status}; inspect before resuming")
    return str(path)


@app.function(image=image, secrets=[secret], volumes={"/results": volume},
              timeout=7200, cpu=1, memory=2048, retries=0)
def pilot_one(model: str, effort: str, split: str, parallelism: int, tag: str):
    """Baseline prompt on one split for one solver setting; records tokens, latency, and cost."""
    from experiments.api_baseline import evaluate
    from experiments.decompevolve_v2 import budget

    config = json.loads((Path("/workspace") / f"{CONFIG}.json").read_text())
    config.update(model=model, reasoning_effort=effort)
    path = Path("/results") / "pilots" / tag / f"{model}-{effort}-{split}"
    path.mkdir(parents=True, exist_ok=True)
    config_file = Path("/tmp") / f"{model}-{effort}.json"
    config_file.write_text(json.dumps(config))
    ledger = budget.RunBudget(path, None, volume.commit)
    try:
        evaluate.main(["--config", str(config_file), "--split", split, "--parallelism", str(parallelism),
                       "--run-dir", str(path / "eval")], checkpoint=volume.commit, budget=ledger)
    finally:
        volume.commit()
    summary = json.loads((path / "eval/summary.json").read_text())
    rows = [json.loads(line) for line in (path / "eval/predictions.jsonl").read_text().splitlines()]
    outputs = sorted((r.get("usage") or {}).get("output_tokens") or 0 for r in rows)
    latency = sorted(r.get("latency_seconds") or 0 for r in rows)
    return dict(model=model, effort=effort, split=split, accuracy=summary["accuracy"],
                status=summary["status_counts"], cost_usd=round(ledger.charged, 4),
                out_mean=round(sum(outputs) / len(outputs)), out_max=outputs[-1],
                out_p90=outputs[int(0.9 * (len(outputs) - 1))], latency_max=round(latency[-1]),
                by_difficulty={k: v["accuracy"] for k, v in summary["by_difficulty"].items()})


@app.local_entrypoint()
def pilot(models: str = "gpt-5.1", efforts: str = "none,low", split: str = "val",
          parallelism: int = 10, tag: str = "p1"):
    jobs = [(m, e, split, parallelism, tag) for m in models.split(",") for e in efforts.split(",")]
    for result in pilot_one.starmap(jobs, return_exceptions=True):
        print(json.dumps(result if isinstance(result, dict) else repr(result), ensure_ascii=False))


@app.local_entrypoint()
def launch(run_id: str, baseline_usd: float = 8.0, gepa_usd: float = 23.0, v2_usd: float = 29.0,
           metric_calls: int = 400, parallelism: int = 10):
    """Start all three arms concurrently, each with its own hard dollar allowance.

    Each allowance includes one evaluation wave held at its output ceiling (about $6.6 for
    gpt-5.1 at 65536 tokens and parallelism 10). Stopping rules keep that amount unspent, so
    expected spend is roughly the allowance minus that wave reserve.
    """
    plan = [("baseline", baseline_usd), ("gepa", gepa_usd), ("v2", v2_usd)]
    for arm, usd in plan:
        call = run.spawn(arm, run_id, usd, metric_calls, parallelism)
        print(f"{arm}: {call.object_id} (allowance ${usd})")


FINAL_ARTIFACTS = ("optimization.json", "best_prompt.txt", "test", "finalists",
                   "final_selection.json", "final_best_prompt.txt")


@app.function(image=image, volumes={"/results": volume}, timeout=600, cpu=0.25, memory=512)
def prepare_extension(source: str, target: str, arm: str, metric_calls: int, max_api_usd: float):
    """Copy a finished arm and reopen its search at a larger rollout limit.

    The source run is left untouched. In the copy, the finished run's final artifacts move to
    at-<old limit>/, and only max_metric_calls and max_api_usd change in the manifest, so the
    search resumes from the saved GEPA state with the same code, seed, and configs.
    """
    import shutil

    if arm not in ("gepa", "v2") or not (RUN_ID.fullmatch(source) and RUN_ID.fullmatch(target)):
        raise ValueError("Invalid arm or run ID")
    volume.reload()
    src, dst = Path("/results") / source / arm, Path("/results") / target / arm
    if dst.exists():
        raise FileExistsError(f"{dst} already exists")
    shutil.copytree(src, dst)
    manifest = json.loads((dst / "manifest.json").read_text())
    old_limit = manifest["max_metric_calls"]
    if metric_calls <= old_limit:
        raise ValueError("The extension must raise the rollout limit")
    archive = dst / f"at-{old_limit}"
    archive.mkdir()
    for name in FINAL_ARTIFACTS:
        if (dst / name).exists():
            shutil.move(str(dst / name), str(archive / name))
    manifest.update(max_metric_calls=metric_calls, max_api_usd=max_api_usd)
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    calls = sum(1 for _ in (dst / "rollouts.jsonl").open())
    (dst / "continuation.json").write_text(json.dumps({
        "source_run": f"{source}/{arm}", "source_calls": calls, "previous_limit": old_limit,
        "new_limit": metric_calls, "max_api_usd": max_api_usd, "archived": sorted(p.name for p in archive.iterdir()),
    }, indent=2) + "\n")
    volume.commit()
    return {"arm": arm, "source_calls": calls, "archived": sorted(p.name for p in archive.iterdir())}


@app.local_entrypoint()
def extend(source: str, target: str, metric_calls: int = 600, gepa_usd: float = 45.0,
           v2_usd: float = 50.0, parallelism: int = 10):
    """Extend finished GEPA and V2 searches in a copy and resume both concurrently."""
    for arm, usd in (("gepa", gepa_usd), ("v2", v2_usd)):
        print(prepare_extension.remote(source, target, arm, metric_calls, usd))
        call = run.spawn(arm, target, usd, metric_calls, parallelism, True)
        print(f"{arm}: {call.object_id} (limit {metric_calls}, allowance ${usd})")
