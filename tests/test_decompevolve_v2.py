import contextlib
import copy
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

HAS_V2 = all(importlib.util.find_spec(p) for p in ("gepa", "scipy"))
if HAS_V2:
    from experiments.decompevolve_v2 import compare, measurement, policy, verification
    from experiments.decompevolve_v2 import optimize as runner


def models():
    # Four shift types, with the last covering a period on the following day.
    variables = [
        {"name": k, "lower": 0, "upper": None, "integer": True}
        for k in ("A", "B", "C", "D")
    ]
    normal = {
        "variables": variables,
        "rows": [{"a": [1, 0, 0, 1], "lower": 2, "upper": None}],
        "objective": [3, 4, 4, 1],
        "offset": 0,
        "sense": "min",
    }
    error = copy.deepcopy(normal)
    error["rows"][0]["a"][-1] = 0
    return {"model": normal, "error_model": error}


@unittest.skipUnless(HAS_V2, "V2 optional dependencies")
class V2Tests(unittest.TestCase):
    def test_n_dimensional_solver_and_rejections(self):
        proposal = models()
        cert = verification.certify(proposal)
        self.assertEqual((cert["answer"], cert["error"]["value"]), (2, 6))
        for name in ("same", "fraction", "unbounded", "dimension", "infeasible"):
            p = copy.deepcopy(proposal)
            if name == "same":
                p["error_model"] = p["model"]
            if name == "fraction":
                p["model"]["offset"] = 0.5
            if name == "unbounded":
                p["model"]["sense"] = "max"  # unbounded
            if name == "dimension":
                p["model"]["objective"].pop()
            if name == "infeasible":
                p["model"]["rows"][0].update(upper=0)
            with self.subTest(name=name), self.assertRaises(ValueError):
                verification.certify(p)

    def test_unseen_mechanism_and_missing_evidence(self):
        r = {
            "split": "train",
            "question": "A shift crosses midnight.",
            "output_text": "Coverage stops.\nAnswer: 3",
            "expected_answer": 2,
            "parsed_answer": 3,
            "status": "incorrect",
        }
        d = {
            "stage": "temporal indexing",
            "status": "grounded",
            "modelable": True,
            "mechanism": "lost cyclic incidence",
            "evidence": "Coverage stops.",
            "condition": "crosses midnight",
            "check": "audit wrap-around",
        }
        self.assertTrue(policy.diagnosis(r, lambda _: json.dumps(d))["modelable"])
        d.update(condition="The previous shift still contributes.", evidence="The first period excludes prior starts.")
        self.assertEqual(policy.diagnosis(r, lambda _: json.dumps(d))["status"], "grounded")
        d.update(status="partial", modelable=True)
        partial = policy.diagnosis(r, lambda _: json.dumps(d))
        self.assertEqual(partial["status"], "partial")
        self.assertFalse(partial["modelable"])
        d.update(evidence="")
        self.assertEqual(
            policy.diagnosis(r, lambda _: json.dumps(d))["status"], "invalid_diagnosis"
        )
        with self.assertRaises(ValueError):
            policy.diagnosis(dict(r, split="val"), lambda _: None)

    def test_health_tracks_actual_calls_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            monitor = runner.CallHealth(path)
            self.assertIsNone(monitor.reason())
            for _ in range(6):
                runner.common.append_log(path / "synthesis_decisions.jsonl", {"reason": "author declined: unsuitable"})
            for _ in range(4):
                runner.common.append_log(path / "diagnoses.jsonl", {"diagnosis": {"status": "diagnosis_limit"}})
            self.assertIsNone(monitor.reason())
            self.assertIsNone(monitor.reason())
            runner.common.append_log(path / "diagnoses.jsonl", {"diagnosis": {"status": "unknown"}})
            for _ in range(5):
                runner.common.append_log(path / "diagnoses.jsonl", {"diagnosis": {"status": "invalid_diagnosis"}})
            self.assertIn("5 consecutive", monitor.reason())

    def test_no_dollar_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = runner.spending.RunBudget(Path(tmp), None)
            ledger.ensure_available(1000)
            self.assertIsNone(runner.search_budget_reason(ledger, {}, None, 20))

    def test_budget_preserves_all_tied_finalists_before_a_new_iteration(self):
        from types import SimpleNamespace
        nano = dict(model="gpt-5.4-nano", max_output_tokens=65536)
        spec = dict(condition="full", task=nano, diagnosis=nano, reflection=nano,
                    author=dict(model="gpt-5.4", max_output_tokens=16384), split_ids={"test": list(range(30))},
                    parallelism=4)
        ledger = SimpleNamespace(charged=2, limit=22)
        state = SimpleNamespace(program_full_scores_val_set=[0.65, 0.8])
        self.assertIsNone(runner.search_budget_reason(ledger, spec, state, 20))
        state.program_full_scores_val_set += [0.8, 0.8, 0.8]
        self.assertIsNotNone(runner.search_budget_reason(ledger, spec, state, 20))

    def test_responses_wire_schema_and_spending_reservations(self):
        import httpx
        from openai import AsyncOpenAI

        requests = []
        def transport(req):
            payload = json.loads(req.content)
            requests.append(payload)
            fmt = payload["text"]["format"]
            self.assertTrue(fmt["strict"])
            schema = fmt["schema"]
            self.assertFalse(schema["additionalProperties"])
            self.assertEqual(set(schema["required"]), set(schema["properties"]))
            answer = (
                {"status": "partial", "condition": "cost of allocation", "stage": "total cost",
                 "mechanism": "intermediate arithmetic unknown", "evidence": "allocation implies 22",
                 "check": "recompute the total", "modelable": False}
                if fmt["name"] == "diagnosis" else {"question": "Variant?", "answer": 22, "decline": ""}
            )
            return httpx.Response(200, json={
                "id": "resp_offline", "object": "response", "status": "completed",
                "output": [{"type": "message", "role": "assistant", "status": "completed",
                            "content": [{"type": "output_text", "text": json.dumps(answer), "annotations": []}]}],
                "usage": {"input_tokens": 200, "output_tokens": 100, "total_tokens": 300},
            })
        sdk = AsyncOpenAI(api_key="offline", http_client=httpx.AsyncClient(transport=httpx.MockTransport(transport)))
        with tempfile.TemporaryDirectory() as tmp, runner.providers.DeadlineClient(sdk, 2) as client:
            path = Path(tmp)
            ledger = runner.spending.RunBudget(path, 1)
            client.budget = ledger
            config = {"provider": "openai", "model": "gpt-5.4-nano", "reasoning_effort": "low",
                      "max_output_tokens": 8192, "response_format": policy.DIAGNOSIS_FORMAT}
            record = {"split": "train", "status": "incorrect", "question": "Minimize cost.",
                      "output_text": "Two allocations cost 25.\nAnswer: 25", "parsed_answer": 25, "expected_answer": 22}
            ask = lambda prompt: runner.providers.reflect(client, config, prompt)[0]
            self.assertEqual(policy.diagnosis(record, ask)["status"], "partial")
            config.update(model="gpt-5.4", response_format=policy.AUTHOR_FORMAT)
            author = policy.Author(path, lambda prompt: runner.providers.reflect(client, config, prompt), 100000)
            q, cert = author.generate("test", {"question": "Original?", "difficulty": "Easy"}, {}, set())
            self.assertEqual((q, cert["answer"]), ("Variant?", 22))
            self.assertEqual([r["text"]["format"]["name"] for r in requests], ["diagnosis", "variant"])
            self.assertAlmostEqual(ledger.charged, (200*.2 + 100*1.25 + 200*2.5 + 100*15)/1e6)
            # An interrupted call keeps its reservation across process restart.
            ledger.reserve(requests[-1])
            client.budget = runner.spending.RunBudget(path, ledger.charged + .001)
            with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
                runner.providers.reflect(client, config, "would exceed the allowance")
            self.assertEqual(len(requests), 2)

    def test_answer_only_mistake_requests_a_check_without_a_diagnosis_call(self):
        ask = MagicMock()
        record = {"split": "train", "status": "incorrect", "output_text": "Answer: -3"}
        feedback = policy.diagnosis(record, ask)
        self.assertEqual((feedback["status"], feedback["reason"]), ("unknown", "answer_only"))
        self.assertIn("calculation", feedback["check"])
        self.assertFalse(feedback["modelable"])
        self.assertNotIn("check", policy.diagnosis(dict(record, status="correct"), ask))
        ask.assert_not_called()

    def test_all_validation_ties_get_tested_and_ranked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            prompts = ["seed", "first", "second", "third"]
            runner.write_json(path / "optimization.json", {
                "best_idx": 1, "val_aggregate_scores": [0.5, 0.8, 0.8, 0.8],
                "candidates": [{"instructions": text} for text in prompts],
            })
            runner.write_json(path / "manifest.json", {"parallelism": 4, "max_api_usd": 1, "split_ids": {"test": [4, 8]}})
            (path / "best_prompt.txt").write_text("first\n")
            def evaluate_node(opts, **kwargs):
                test = Path(opts[opts.index("--run-dir") + 1])
                test.mkdir()
                score = 1 if test.name == "test" else 2
                runner.write_json(test / "summary.json", {
                    "completed": True, "records_written": 2, "correct": score, "accuracy": score / 2,
                })
                return 0
            with patch.object(runner.evaluate, "main", side_effect=evaluate_node) as calls:
                self.assertEqual(runner.evaluate_finalists(path), 0)
                self.assertEqual(calls.call_count, 3)
            selection = json.loads((path / "final_selection.json").read_text())
            self.assertEqual([r["node"] for r in selection["finalists"]], [1, 2, 3])
            self.assertEqual(selection["selected_node"], 2)
            self.assertEqual((path / "final_best_prompt.txt").read_text(), "second\n")

    def test_single_author_self_check_and_token_bound(self):
        source = {"question": "Original staffing across midnight", "difficulty": "Hard"}
        proof = {"source_response": "Coverage stops.", "source_reference": 2}
        with tempfile.TemporaryDirectory() as directory:
            call = MagicMock(return_value=('{"question":"New shift?", "answer":-2}', {"total_tokens": 20}))
            author = policy.Author(Path(directory), call, 100000)
            for _ in range(2):
                _, result = author.generate("x", source, {}, set(), proof)
                self.assertEqual(result["answer"], -2)
            call.assert_called_once()
            context = json.loads(call.call_args.args[0].splitlines()[-1])
            self.assertEqual(context["source_evidence"], proof)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                author.generate("x", source, {}, {"new shift?"}, proof)
            with self.assertRaisesRegex(ValueError, "budget"):
                policy.Author(Path(directory), call, 1).generate("y", source, {}, set())
            call.assert_called_once()
            for key, payload in (("invalid", {"question": "Q", "answer": True}),
                                 ("decline", {"decline": "ambiguous"})):
                call.return_value = json.dumps(payload), {"total_tokens": 20}
                with self.assertRaises(ValueError):
                    author.generate(key, source, {}, set())

    def test_gepa_entrypoint_resume_and_test_without_network(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            contextlib.ExitStack() as stack,
        ):
            path = Path(directory) / "run"
            client = MagicMock()
            stack.enter_context(
                patch.object(runner.evaluate, "create_client", return_value=client)
            )
            stack.enter_context(
                patch.object(runner.providers, "create_client", return_value=client)
            )
            stack.enter_context(patch.object(runner, "load_environment"))
            stack.enter_context(patch.object(runner.evaluate, "load_environment"))

            def wave(client, rows, config, prompt):
                result = []
                for idx, r in enumerate(rows):
                    correct = prompt.startswith("Check") or idx % 2 == 1
                    result.append(
                        {
                            "index": r["index"],
                            "question": r["question"],
                            "expected_answer": r["answer"],
                            "parsed_answer": r["answer"]
                            if correct
                            else r["answer"] + 1,
                            "output_text": "Coverage stops.\nAnswer: 1",
                            "correct": correct,
                            "status": "correct" if correct else "incorrect",
                            "usage": {},
                            "latency_seconds": 0,
                        }
                    )
                return result

            def reflect(client, config, prompt):
                body = json.loads(prompt.splitlines()[-1])
                if prompt.startswith(policy.DIAGNOSE):
                    output = {
                        "status": "grounded",
                        "stage": "indexing",
                        "condition": body["question"][:15],
                        "evidence": "Coverage stops.",
                        "mechanism": "missed incidence",
                        "check": "verify incidence",
                        "modelable": True,
                    }
                elif prompt.startswith(policy.AUTHOR):
                    self.assertEqual(config["model"], "gpt-5.4")
                    output = {"question": "A different shift crosses midnight.", "answer": 2}
                else:
                    return "Check the problem-specific constraints.", {
                        "total_tokens": 50
                    }
                tag = body.get("variant_tag")
                if tag and "question" in output:
                    output["question"] += " Variant " + tag
                    output["answer"] = 20 if tag.endswith("-B") else 10
                return json.dumps(output), {"total_tokens": 50}

            stack.enter_context(
                patch.object(runner.providers, "evaluate_wave", side_effect=wave)
            )
            stack.enter_context(
                patch.object(runner.evaluate, "evaluate_wave", side_effect=wave)
            )
            stack.enter_context(
                patch.object(runner.providers, "reflect", side_effect=reflect)
            )
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            args = ["--max-api-usd", "75", "--run-dir", str(path), "--max-metric-calls", "108"]
            with patch.object(
                runner,
                "monotonic",
                side_effect=lambda: (
                    100000 if (path / "train_batches.jsonl").exists() else 0
                ),
            ):
                self.assertEqual(
                    runner.main(args, deadline=20000), runner.evaluate.PAUSED
                )
            self.assertTrue((path / "optimizer/gepa_state.bin").exists())
            self.assertEqual(runner.main(args + ["--resume"]), 0)
            report = json.loads((path / "test/summary.json").read_text())
            self.assertTrue(report["completed"])
            self.assertEqual(report["records_written"], 30)
            self.assertTrue((path / "synthetic.jsonl").is_file())
            self.assertLessEqual(
                json.loads((path / "optimization.json").read_text())[
                    "task_api_calls_logged"
                ],
                108,
            )
            from scripts.summarize_budget import summarize

            self.assertGreater(summarize(path)["roles"]["author"]["calls"], 0)
            self.assertEqual(summarize(path)["roles"]["review"]["calls"], 0)
            for condition in ("reflection-only", "diagnosis-only", "full-once"):
                control = Path(directory) / condition
                self.assertEqual(
                    runner.main(
                        [
                            "--max-api-usd", "75",
                            "--run-dir",
                            str(control),
                            "--condition",
                            condition,
                            "--max-metric-calls",
                            "108",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    (control / "authoring.jsonl").exists(), condition == "full-once"
                )
                self.assertEqual(
                    (control / "diagnoses.jsonl").exists(),
                    condition != "reflection-only",
                )

            # Inject both limit types on the normal GEPA entry point, including
            # a failed author call followed by a successful later opportunity.
            limited = Path(directory) / "limited"
            missed = set()
            def reflect_with_limits(client, config, prompt):
                for role, start in (("diagnosis", policy.DIAGNOSE), ("mutation", policy.MUTATE),
                                    ("author", policy.AUTHOR)):
                    if role not in missed and prompt.startswith(start):
                        missed.add(role)
                        raise runner.providers.ReflectionLimit(
                            "Reflection timed out" if role == "mutation" else "Reflection reached its token limit"
                        )
                return reflect(client, config, prompt)
            with patch.object(runner.providers, "reflect", side_effect=reflect_with_limits):
                self.assertEqual(runner.main(["--run-dir", str(limited), "--max-api-usd", "75",
                                               "--max-metric-calls", "180"]), 0)
            self.assertEqual(missed, {"diagnosis", "mutation", "author"})
            self.assertTrue((limited / "final_selection.json").is_file())
            self.assertTrue((limited / "synthetic.jsonl").is_file())

            diag = Path(directory) / "diagnosis-only"
            once = Path(directory) / "full-once"
            report = compare.compare(
                [path, diag, Path(directory) / "reflection-only", once]
            )
            self.assertIsNone(compare.compare([path])["synthesis"])
            synthesis_only = compare.compare([diag, path])
            self.assertEqual(synthesis_only["synthesis"], report["synthesis"])
            self.assertIsNone(synthesis_only["diagnosis"])
            self.assertEqual(report["diagnosis"]["n"], 30)
            self.assertEqual(report["exposure"]["full-once"]["accepted"], 1)
            stack.enter_context(patch.object(measurement, "load_environment"))
            for kind, base in (("factorial", diag), ("actual", once)):
                before = (base / "optimization.json").read_bytes()
                audit = measurement.run(base, limit=1)
                self.assertEqual(audit["scored"], 1, audit)
                case = json.loads((base / "transfer_audit/cases.jsonl").read_text())
                self.assertEqual(len(case["scores"]), 5 if kind == "factorial" else 2)
                self.assertNotEqual(case["a"]["answer"], case["b"]["answer"])
                for event in policy.read_log(base / "transfer_audit/calls.jsonl"):
                    if (
                        event["role"] == "audit_mutation"
                        and event["status"] == "finished"
                    ):
                        self.assertNotIn(case["b"]["question"], event["input"])
                with patch.object(
                    runner.providers, "reflect", side_effect=AssertionError
                ):
                    self.assertEqual(measurement.run(base, limit=1), audit)
                self.assertEqual((base / "optimization.json").read_bytes(), before)

    def test_persistent_pool_replays_and_reuses_without_consecutive_exposure(self):
        from types import SimpleNamespace

        from gepa.core.data_loader import ListDataLoader

        from experiments.gepa.optimize import DifficultySampler

        train = [
            {"index": i, "question": str(i), "difficulty": d}
            for i, d in enumerate(("Easy", "Medium", "Hard"), 1)
        ]
        probe = {
            "index": -1,
            "question": "variant",
            "difficulty": "Hard",
            "answer": 4,
            "split": "train",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "synthetic.jsonl").write_text(
                json.dumps({"source": 3, "iteration": 0, "row": probe}) + "\n"
            )
            selected = []
            for i in range(50):
                loader = ListDataLoader(train)
                sampler = policy.Sampler(train, 42, root, loader, object())
                state = SimpleNamespace(i=i)
                with patch.object(sampler, "new_probe", return_value=None):
                    batch = sampler.next_minibatch_ids(loader, state)
                    self.assertEqual(sampler.next_minibatch_ids(loader, state), batch)
                if 3 in batch:
                    selected.append(i)
                    self.assertEqual(
                        batch[:2],
                        DifficultySampler.next_minibatch_ids(sampler, loader, state)[
                            :2
                        ],
                    )
                    self.assertEqual(batch[2], 3)
            self.assertGreater(len(selected), 1)
            self.assertTrue(all(b - a >= 3 for a, b in zip(selected, selected[1:])))
            self.assertEqual(
                len(list(policy.read_log(root / "pool_batches.jsonl"))), 50
            )

    def test_label_conflict_excluded_from_revision_and_synthesis(self):
        from types import SimpleNamespace

        record = {
            "index": 9,
            "split": "train",
            "question": "How many types?",
            "output_text": "Profit is 623; one type.\nAnswer: 1",
            "status": "incorrect",
            "correct": False,
            "expected_answer": 623,
            "parsed_answer": 1,
        }
        d = {
            "status": "label_conflict",
            "condition": "How many types?",
            "evidence": "Profit is 623; one type.",
            "mechanism": "count versus objective",
        }
        with tempfile.TemporaryDirectory() as tmp:
            adapter = object.__new__(policy.Adapter)
            adapter.ask = lambda _: json.dumps(d)
            adapter.diagnostics = Path(tmp) / "diagnoses.jsonl"
            data = adapter.make_reflective_dataset(
                {}, SimpleNamespace(trajectories=[record], scores=[0]), ["instructions"]
            )
            self.assertEqual(data["instructions"], [])
            self.assertFalse(
                json.loads(adapter.diagnostics.read_text())["diagnosis"]["modelable"]
            )

    def test_documented_cyclic_example(self):
        for demand, expected in [([4, 2, 3, 4], (16, 25)), ([6, 2, 4, 5], (22, 35))]:
            p = models()
            for k, m in p.items():
                m["rows"] = [
                    {
                        "a": [int(j == i or j == (i - 1) % 4) for j in range(4)],
                        "lower": d,
                        "upper": None,
                    }
                    for i, d in enumerate(demand)
                ]
                if k == "error_model":
                    m["rows"][0]["a"][3] = 0
            certificate = verification.certify(p)
            self.assertEqual(
                (certificate["answer"], certificate["error"]["value"]), expected
            )
