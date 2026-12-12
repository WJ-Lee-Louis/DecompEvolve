"""Per-run OpenAI Standard token allowance (USD); one writer per run directory."""

import json
import math
from pathlib import Path
from uuid import uuid4

from experiments.api_baseline.providers import RequestSizeLimit

# USD per million tokens. Reserve input at its uncached rate.
RATES = {"gpt-5.4-nano": (0.20, 1.25), "gpt-5.4": (2.50, 15.0)}


SHORT_CONTEXT_INPUT_BOUND = 272000


def max_request_cost(config):
    input_rate, output_rate = RATES[config["model"]]
    return (SHORT_CONTEXT_INPUT_BOUND * input_rate + config["max_output_tokens"] * output_rate) / 1e6


class RunBudget:
    def __init__(self, path: Path, limit: float, checkpoint=None):
        if limit is not None and (not math.isfinite(limit) or limit <= 0):
            raise ValueError("Set a positive finite API budget in USD")
        self.limit = limit
        self.path = path / "api_budget.jsonl"
        self.checkpoint = checkpoint
        charges = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                charges[row["id"]] = row["charge_usd"]
        self.charged = sum(charges.values())

    def record(self, entry):
        with self.path.open("a") as log:
            log.write(json.dumps(entry) + "\n")
        if self.checkpoint:
            self.checkpoint()

    @staticmethod
    def reservation_cost(request):
        model = request["model"]
        if model not in RATES:
            raise RuntimeError(f"No verified price for {model}")
        input_rate, output_rate = RATES[model]
        # UTF-8 bytes bound ordinary text tokens. Include protocol overhead.
        input_bound = len(json.dumps(request, ensure_ascii=False).encode()) + 1024
        if input_bound > SHORT_CONTEXT_INPUT_BOUND:
            raise RequestSizeLimit("Request exceeds budget estimator's short-context range")
        return (input_bound * input_rate + request["max_output_tokens"] * output_rate) / 1e6

    def ensure_available(self, charge):
        if self.limit is not None and self.charged + charge > self.limit:
            raise RuntimeError(f"API budget exhausted: charged/reserved ${self.charged:.3f}, "
                               f"next reservation ${charge:.3f}, allowance ${self.limit:.2f}")

    def reserve(self, request):
        charge = self.reservation_cost(request)
        self.ensure_available(charge)
        entry = {"id": uuid4().hex, "model": request["model"], "charge_usd": charge, "status": "reserved"}
        self.charged += charge
        self.record(entry)
        return entry

    def settle(self, entry, usage):
        if usage is None or usage.input_tokens is None or usage.output_tokens is None:
            return  # A missing response or usage keeps the entire reservation.
        input_rate, output_rate = RATES[entry["model"]]
        charge = (usage.input_tokens * input_rate + usage.output_tokens * output_rate) / 1e6
        self.record(dict(entry, charge_usd=charge, status="settled",
                         input_tokens=usage.input_tokens, output_tokens=usage.output_tokens))
        self.charged += charge - entry["charge_usd"]
