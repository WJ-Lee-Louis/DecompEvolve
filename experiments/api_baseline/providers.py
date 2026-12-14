"""Provider requests for the shared tool-free evaluator."""
import asyncio
import os
import time
from pathlib import Path

from openai import APIConnectionError, APITimeoutError, RateLimitError

from .evaluation import build_request, evaluate_one, parse_answer, task_instructions

EXAONE_URL = "https://api.exaone.ai/v1"
LUXIA_URL = "https://bridge.luxiacloud.com"
LUXIA_CHAT = "/llm/openai/chat/completions/dynamic/create"
KEY_NAMES = {"openai": "OPENAI_API_KEY", "exaone": "EXAONE_API_KEY", "luxia": "LUXIA_API_KEY"}
EFFORTS = {
    "openai": ("low", "medium", "high", "xhigh", "max"),
    "exaone": ("low", "high", "max"),
    "luxia": ("none", "low", "medium", "high", "xhigh"),
}
REQUEST_TIMEOUTS = (asyncio.TimeoutError, APITimeoutError)
TRANSIENT_ERRORS = (APIConnectionError, APITimeoutError, RateLimitError)
MAX_TRANSIENT_RETRIES = 5
RETRY_BACKOFF_SECONDS = 5


class DeadlineClient:
    """Reuse one async SDK session across synchronous experiment batches."""

    def __init__(self, sdk, timeout):
        self.sdk = sdk
        self.budget = None
        self.timeout = timeout
        self.loop = asyncio.new_event_loop()

    def run(self, awaitable):
        return self.loop.run_until_complete(awaitable)

    async def request(self, mode, payload):
        reservation = self.budget.reserve(payload) if self.budget else None
        if mode == "luxia":
            from openai import Omit
            from openai.types.chat import ChatCompletion

            pending = self.sdk.post(
                LUXIA_CHAT, cast_to=ChatCompletion, body=payload,
                options={"headers": {"Authorization": Omit()}},
            )
        else:
            send = self.sdk.chat.completions.create if mode == "exaone" else self.sdk.responses.create
            pending = send(**payload)
        response = await asyncio.wait_for(pending, timeout=self.timeout)
        if reservation:
            if mode == "luxia":
                self.budget.settle(reservation, response.usage, chat=True)
            else:
                self.budget.settle(reservation, response.usage)
        return response

    def close(self):
        try:
            self.run(self.sdk.close())
        finally:
            self.loop.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class RequestSizeLimit(ValueError):
    """Request outside the configured input size allowance; no API call was made."""


class ReflectionLimit(RuntimeError):
    """One unavailable auxiliary answer; preserve any reported usage."""
    def __init__(self, message, usage=None):
        super().__init__(message)
        self.usage = usage


def context_limit(exc):
    return isinstance(exc, RequestSizeLimit) or getattr(exc, "code", None) == "context_length_exceeded"



def validate_config(config):
    provider = config.get("provider", "openai")
    if provider not in KEY_NAMES:
        raise ValueError("provider must be openai, exaone, or luxia")
    if config.get("reasoning_effort") not in EFFORTS[provider]:
        raise ValueError(f"Invalid reasoning_effort for {provider}: choose from {', '.join(EFFORTS[provider])}")
    if type(config.get("max_output_tokens")) is not int or config["max_output_tokens"] <= 0:
        raise ValueError("max_output_tokens must be a positive integer")
    model = config.get("model")
    if not isinstance(model, str) or not model.strip() or Path(model).name != model or model in (".", ".."):
        raise ValueError("model must be a valid model ID without path separators")
    timeout = config.get("timeout_seconds")
    if not isinstance(timeout, (int, float)) or not 0 < timeout < float("inf"):
        raise ValueError("timeout_seconds must be positive and finite")
    return provider


def create_client(config):
    from openai import AsyncOpenAI, OpenAI

    provider = config.get("provider", "openai")
    key_name = KEY_NAMES[provider]
    key = os.environ.get(key_name, "").strip()
    if provider == "luxia":
        key = key or os.environ.get("LUIXA_API_KEY", "").strip()
    if not key:
        raise ValueError(f"Set {key_name} in .env or the remote Secret")
    options = {"max_retries": 0, "timeout": config["timeout_seconds"]}
    if provider == "luxia":
        return DeadlineClient(
            AsyncOpenAI(api_key=key, base_url=LUXIA_URL,
                        default_headers={"apikey": key}, **options),
            timeout=config["timeout_seconds"],
        )
    if "provider" in config:
        url = EXAONE_URL if provider == "exaone" else "https://api.openai.com/v1"
        return DeadlineClient(AsyncOpenAI(api_key=key, base_url=url, **options),
                              timeout=config["timeout_seconds"])
    return OpenAI(**options)


def exaone_request(config, instructions, text):
    return {
        "model": config["model"],
        "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": text}],
        "max_tokens": config["max_output_tokens"],
        "reasoning_effort": config["reasoning_effort"],
        "stream": False,
    }


def luxia_request(config, messages):
    request = {
        "model": config["model"],
        "messages": messages,
        "max_completion_tokens": config["max_output_tokens"],
        "stream": False,
    }
    if config["reasoning_effort"] != "none":
        request["reasoning_effort"] = config["reasoning_effort"]
    if config.get("response_format"):
        schema = config["response_format"].copy()
        request["response_format"] = {
            "type": "json_schema",
            "json_schema": {key: value for key, value in schema.items() if key != "type"},
        }
    return request


def task_request(question, config, prompt):
    if config.get("provider") == "luxia":
        return luxia_request(config, [
            {"role": "system", "content": task_instructions(config, prompt)},
            {"role": "user", "content": question},
        ])
    if config.get("provider") == "exaone":
        return exaone_request(config, task_instructions(config, prompt), question)
    return build_request(question, config, prompt)


def exaone_response(response):
    raw = response.model_dump(mode="json")
    choices = raw.get("choices") or []
    choice = choices[0] if choices else {}
    message = choice.get("message") or {}
    usage = raw.get("usage") or {}
    normalized = {
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "input_tokens_details": usage.get("prompt_tokens_details"),
        "output_tokens_details": {
            "reasoning_tokens": usage.get("reasoning_tokens") or
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        },
    }
    finish = choice.get("finish_reason")
    if message.get("tool_calls") or message.get("function_call") or finish in ("tool_calls", "function_call"):
        status = "unexpected_tool_call"
    elif message.get("refusal") or finish == "content_filter":
        status = "refusal"
    elif finish == "length":
        status = "token_limit"
    else:
        status = "completed" if finish == "stop" else "incomplete"
    return raw, message.get("content") or "", normalized, status


def openai_response(response):
    raw = response.model_dump(mode="json")
    status = raw.get("status")
    items = raw.get("output") or []
    if any(item.get("type", "").endswith("_call") for item in items):
        status = "unexpected_tool_call"
    elif (raw.get("incomplete_details") or {}).get("reason") == "max_output_tokens":
        status = "token_limit"
    elif status != "completed":
        status = "incomplete"
    elif any(content.get("type") == "refusal" for item in items for content in item.get("content", [])):
        status = "refusal"
    return raw, response.output_text or "", raw.get("usage"), status


async def evaluate_new_task(client, row, config, prompt):
    start = time.monotonic()
    record = {"index": row["index"], "question": row["question"], "expected_answer": row["answer"]}
    provider = config["provider"]
    try:
        request = task_request(row["question"], config, prompt)
        for attempt in range(MAX_TRANSIENT_RETRIES):
            try:
                response = await client.request(provider, request)
                break
            except TRANSIENT_ERRORS:
                if attempt == MAX_TRANSIENT_RETRIES - 1:
                    raise
                await asyncio.sleep(RETRY_BACKOFF_SECONDS * (2 ** attempt))
        decode = exaone_response if provider in ("exaone", "luxia") else openai_response
        raw, text, usage, status = decode(response)
    except Exception as exc:
        status = "timeout" if isinstance(exc, REQUEST_TIMEOUTS) else "api_error"
        if context_limit(exc):
            status = "token_limit"
        return dict(record, status=status, correct=False, parsed_answer=None, output_text="",
                    error_type=type(exc).__name__, http_status=getattr(exc, "status_code", None),
                    budget_error=str(exc) if isinstance(exc, RuntimeError) else None,
                    error_code=getattr(exc, "code", None), error_param=getattr(exc, "param", None),
                    request_id=getattr(exc, "request_id", None),
                    latency_seconds=time.monotonic() - start, usage=None)
    parsed = parse_answer(text)
    if status == "completed":
        status = "format_error" if parsed is None else "correct" if parsed == row["answer"] else "incorrect"
    return dict(record, status=status, correct=status == "correct", parsed_answer=parsed, output_text=text,
                response=raw, usage=usage, latency_seconds=time.monotonic() - start)


def evaluate_task(client, row, config, prompt):
    if "provider" not in config:
        return evaluate_one(client, row, config, prompt)
    return client.run(evaluate_new_task(client, row, config, prompt))


def evaluate_wave(client, rows, config, prompt):
    if isinstance(client, DeadlineClient) and client.budget is not None:
        reserve = 0
        for row in rows:
            try:
                reserve += client.budget.reservation_cost(task_request(row["question"], config, prompt))
            except RequestSizeLimit:
                continue  # The per-row request records token_limit without sending.

        client.budget.ensure_available(reserve)
    async def evaluate():
        return await asyncio.gather(*(evaluate_new_task(client, row, config, prompt) for row in rows))

    return client.run(evaluate())


def reflect(client, config, prompt):
    provider = config["provider"]
    if provider == "luxia":
        request = luxia_request(config, [{"role": "user", "content": prompt}])
        decode = exaone_response
    elif provider == "exaone":
        request = exaone_request(config, "Follow the prompt revision instructions.", prompt)
        decode = exaone_response
    else:
        request = {
            "model": config["model"], "input": prompt, "reasoning": {"effort": config["reasoning_effort"]},
            "max_output_tokens": config["max_output_tokens"], "tools": [], "tool_choice": "none", "store": False,
        }
        if config.get("response_format"):
            request["text"] = {"format": config["response_format"]}
        decode = openai_response
    try:
        response = client.run(client.request(provider, request))
        _, text, usage, status = decode(response)
    except REQUEST_TIMEOUTS:
        raise ReflectionLimit("Reflection timed out") from None
    except RuntimeError:
        raise
    except Exception as exc:
        if context_limit(exc):
            raise ReflectionLimit("Reflection input exceeded the context window") from None
        raise RuntimeError(f"Reflection API failed ({type(exc).__name__}, HTTP {getattr(exc, 'status_code', None)}, code={getattr(exc, 'code', None)}, param={getattr(exc, 'param', None)}, request_id={getattr(exc, 'request_id', None)})") from None
    if status == "token_limit":
        raise ReflectionLimit("Reflection reached its token limit", usage)
    if status != "completed" or not text or not text.strip():
        raise RuntimeError(f"Reflection returned no complete text (status={status})")
    return text, usage
