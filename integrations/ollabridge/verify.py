#!/usr/bin/env python3
"""Verify one live provider directly and optionally through OllaBridge Cloud's adapter."""

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


MESSAGES = [
    {"role": "user", "content": "Answer in one short sentence. What planet do humans live on?"}
]


class NoRedirect(HTTPRedirectHandler):
    """Keep the provider key scoped to the endpoint the operator specified."""

    def redirect_request(self, *args, **kwargs):
        return None


def check(condition, message):
    if not condition:
        raise ValueError(message)


class EventCheck:
    """Track what a streaming OpenAI client must receive."""

    def __init__(self):
        self.content = False
        self.finished = False
        self.usage = False

    def accept(self, chunk, model):
        check(isinstance(chunk, dict) and not chunk.get("error"), "Chat stream returned an error")
        check(chunk.get("object") == "chat.completion.chunk", "Unexpected SSE chunk object type")
        check(chunk.get("model") == model, "SSE chunk model differs from the requested model")
        for choice in chunk.get("choices", []):
            self.content |= bool((choice.get("delta") or {}).get("content"))
            self.finished |= bool(choice.get("finish_reason"))
        usage = chunk.get("usage")
        self.usage |= isinstance(usage, dict) and isinstance(usage.get("total_tokens"), int)

    def finish(self):
        check(self.content, "SSE produced no assistant text")
        check(self.finished, "SSE produced no finish reason")
        check(self.usage, "SSE produced no token usage despite stream_options.include_usage")


def check_models(models, model):
    check(isinstance(models, list), "Model discovery returned an invalid data list")
    check(any(isinstance(entry, dict) and entry.get("id") == model for entry in models),
          f"Model discovery did not list {model}")


def check_chat(result, model):
    check(isinstance(result, dict) and result.get("object") == "chat.completion",
          "Unexpected chat completion object type")
    check(result.get("model") == model, "Chat completion model differs from the requested model")
    choices = result.get("choices") or []
    check(bool(choices), "Chat completion returned no choices")
    message = choices[0].get("message") or {}
    check(message.get("role") == "assistant" and bool(message.get("content")),
          "Chat completion produced no assistant text")


def verify_http(base_url, key, model, timeout, max_tokens, *, expected_provider=None):
    open_url = build_opener(NoRedirect()).open
    models_url = f"{base_url}/models"
    auth_statuses = {401, 403}
    if urlsplit(base_url).hostname.endswith(".hf.jobs"):
        # A protected Jobs URL can conceal the application from unauthenticated callers.
        auth_statuses.add(404)
    try:
        with open_url(models_url, timeout=timeout):
            raise ValueError("Model discovery accepted a request without a provider key")
    except HTTPError as exc:
        with exc:
            check(exc.code in auth_statuses, f"Unauthenticated model discovery returned HTTP {exc.code}")

    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    with open_url(Request(models_url, headers=headers), timeout=timeout) as response:
        catalog = json.load(response)
        check(isinstance(catalog, dict), "Model discovery returned an invalid object")
        check_models(catalog.get("data"), model)

    completion_url = f"{base_url}/chat/completions"
    payload = {"model": model, "messages": MESSAGES, "max_tokens": max_tokens, "stream": False}
    request = Request(completion_url, data=json.dumps(payload).encode(), headers=headers)
    with open_url(request, timeout=timeout) as response:
        completion = json.load(response)
        check_chat(completion, model)
        if expected_provider:
            provenance = completion.get("ollabridge") or {}
            check(provenance.get("provider") == expected_provider,
                  f"OllaBridge Cloud response did not route to {expected_provider}")

    payload.update(stream=True, stream_options={"include_usage": True})
    request = Request(completion_url, data=json.dumps(payload).encode(), headers=headers)
    stream = EventCheck()
    done = False
    with open_url(request, timeout=timeout) as response:
        check(response.headers.get_content_type() == "text/event-stream",
              "Chat stream did not use text/event-stream")
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            if data:
                stream.accept(json.loads(data), model)
    check(done, "Chat stream ended without [DONE]")
    stream.finish()


async def verify_bridge(checkout, base_url, key, model, timeout, max_tokens):
    source = checkout.resolve() / "src"
    path = source / "ollabridge_cloud" / "addons" / "providers" / "adapters" / "openai_compatible.py"
    check(path.is_file(), f"OllaBridge Cloud adapter source missing at {path}")
    sys.path.insert(0, str(source))
    from ollabridge_cloud.addons.providers.adapters.openai_compatible import OpenAICompatibleAdapter
    from ollabridge_cloud.addons.providers.errors import ProviderError

    adapter = OpenAICompatibleAdapter(base_url=base_url, api_key=key, timeout=timeout)
    check(await adapter.health_check(), "OllaBridge Cloud provider health check failed")
    try:
        check_models(await adapter.list_models(), model)
        check_chat(await adapter.chat(model, MESSAGES, max_tokens=max_tokens), model)
        stream = EventCheck()
        async for chunk in adapter.chat_stream(model, MESSAGES, max_tokens=max_tokens):
            stream.accept(chunk, model)
        stream.finish()
    except ProviderError as exc:
        raise ValueError(f"OllaBridge Cloud provider request failed: {exc}") from exc


def api_base(endpoint):
    base = endpoint.rstrip("/")
    parsed = urlsplit(base)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.query or parsed.fragment:
        raise ValueError("use an HTTP(S) URL with no query or fragment")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("set the API key in the environment instead of the URL")
    return base if base.endswith("/v1") else f"{base}/v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="provider URL, with or without the /v1 suffix")
    parser.add_argument("--model", default="cpu-mesh", help="provider model ID")
    parser.add_argument("--bridge-code", type=Path, help="local checkout of ruslanmv/ollabridge-cloud")
    parser.add_argument("--gateway", help="OllaBridge Cloud URL with the same model alias published")
    parser.add_argument("--provider-id", default="cpu-mesh",
                        help="provider ID expected in the OllaBridge Cloud route provenance")
    parser.add_argument("--timeout", type=float, default=120, help="HTTP timeout in seconds")
    parser.add_argument("--max-tokens", type=int, default=128, help="completion token budget")
    args = parser.parse_args()
    key = os.environ.get("CPU_MESH_API_KEY")
    gateway_key = os.environ.get("OLLABRIDGE_API_KEY")
    if not key:
        parser.error("set CPU_MESH_API_KEY to the provider API key")
    if args.gateway and not gateway_key:
        parser.error("set OLLABRIDGE_API_KEY to the OllaBridge Cloud client API key")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.max_tokens <= 0:
        parser.error("--timeout and --max-tokens must be positive")

    try:
        base_url = api_base(args.endpoint)
        verify_http(base_url, key, args.model, args.timeout, args.max_tokens)
        print("Provider passed bearer authentication, model discovery, chat, and SSE checks.")
        if args.bridge_code:
            verify = verify_bridge(args.bridge_code, base_url, key, args.model, args.timeout, args.max_tokens)
            asyncio.run(verify)
            print("OllaBridge Cloud adapter passed health, model discovery, chat, and SSE checks.")
        if args.gateway:
            verify_http(api_base(args.gateway), gateway_key, args.model, args.timeout, args.max_tokens,
                        expected_provider=args.provider_id)
            print("OllaBridge Cloud gateway passed authenticated alias routing and SSE checks.")
    except HTTPError as exc:
        with exc:
            print(f"Verification failed with HTTP {exc.code}.", file=sys.stderr)
        return 1
    except (ImportError, OSError, ValueError) as exc:
        error = str(exc).replace(key, "(redacted)")
        if gateway_key:
            error = error.replace(gateway_key, "(redacted)")
        print(f"Verification failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
