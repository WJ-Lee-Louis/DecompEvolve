"""Dedicated V2 app and volume. No references to V1 runs or checkpoints."""

import re
from pathlib import Path
from time import monotonic

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("decompevolve-v2")
volume = modal.Volume.from_name("decompevolve-v2-results", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_pyproject(
        str(ROOT / "pyproject.toml"), optional_dependencies=["v2"]
    )
    .env({"PYTHONPATH": "/workspace:/workspace/src", "PYTHONUNBUFFERED": "1"})
)
for directory in ("src", "experiments", "data/industryor_optimind"):
    image = image.add_local_dir(
        ROOT / directory,
        "/workspace/" + directory,
        ignore=["**/__pycache__/**", "**/.env", "**/.DS_Store"],
    )


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("decompevolve-api-keys")],
    volumes={"/results": volume},
    cpu=1,
    memory=1024,
    retries=0,
    timeout=86400,
    nonpreemptible=True,
)
def run(
    run_id: str,
    max_metric_calls: int = 1800,
    author_token_budget: int = 300000,
    seed: int = 42,
    parallelism: int = 4,
    resume: bool = False,
    condition: str = "full",
    author_model: str = "gpt-5.4",
    max_api_usd: float | None = None,
):
    from experiments.api_baseline.evaluate import PAUSED
    from experiments.decompevolve_v2.optimize import main

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}", run_id):
        raise ValueError("invalid run ID")
    args = [
        "--condition",
        condition,
        "--run-dir",
        f"/results/{run_id}",
        "--max-metric-calls",
        str(max_metric_calls),
        "--author-model",
        author_model,
        "--author-token-budget",
        str(author_token_budget),
        "--seed",
        str(seed),
        "--parallelism",
        str(parallelism),
    ]
    if max_api_usd is not None:
        args.extend(["--max-api-usd", str(max_api_usd)])
    if resume:
        args.append("--resume")
    try:
        status = main(args, checkpoint=volume.commit, deadline=monotonic() + 85500)
    finally:
        volume.commit()
    if status == PAUSED:
        print(
            "Continuing:",
            run.spawn(
                run_id,
                max_metric_calls,
                author_token_budget,
                seed,
                parallelism,
                True,
                condition,
                author_model,
                max_api_usd,
            ).object_id,
        )
    elif status:
        raise RuntimeError("Inspect the recorded V2 results before resuming.")


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("decompevolve-api-keys")],
    volumes={"/results": volume},
    cpu=1,
    memory=1024,
    timeout=86400,
    retries=0,
)
def measure(run_id: str, limit: int = 12, author_budget: int = 300000):
    """Separate post-search factorial audit of a completed diagnosis-only run."""
    from experiments.decompevolve_v2.measurement import run as transfer

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}", run_id):
        raise ValueError("invalid run ID")
    try:
        return transfer(Path("/results") / run_id, limit, author_budget, volume.commit)
    finally:
        volume.commit()

# The separate app lets already-running searches finish on their original deployment.
finalists_app = modal.App("decompevolve-v2-finalists")


@finalists_app.function(
    image=image,
    secrets=[modal.Secret.from_name("decompevolve-api-keys")],
    volumes={"/results": volume},
    cpu=0.125,
    memory=512,
    timeout=86400,
    retries=0,
)
def finish_finalists(run_id: str, search_call: str):
    """Wait for the existing search/test before starting additional paid evaluations."""
    from time import sleep

    from experiments.api_baseline.evaluate import PAUSED
    from experiments.decompevolve_v2.optimize import evaluate_finalists

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}", run_id):
        raise ValueError("invalid run ID")
    deadline = monotonic() + 85500
    call = modal.FunctionCall.from_id(search_call)
    while True:
        try:
            call.get(timeout=60)
            break
        except (TimeoutError, modal.exception.ConnectionError):
            if monotonic() >= deadline:
                return finish_finalists.spawn(run_id, search_call).object_id
    path = Path("/results") / run_id
    while True:
        volume.reload()
        if (path / "final_selection.json").exists():
            return "completed"
        # A search can hand off to its own continuation near its time limit.
        if (path / "test/summary.json").is_file():
            import json

            summary = json.loads((path / "test/summary.json").read_text())
            if summary["completed"]:
                break
            if summary["status_counts"].get("api_error"):
                raise RuntimeError("Initial test has API errors")
        if monotonic() >= deadline:
            return finish_finalists.spawn(run_id, search_call).object_id
        sleep(60)
    status = evaluate_finalists(path, checkpoint=volume.commit, deadline=deadline)
    if status == PAUSED:
        return finish_finalists.spawn(run_id, search_call).object_id
    if status:
        raise RuntimeError("Finalist test did not complete")
    return "completed"
