"""
Streaming client for the Claude Messages API, written directly on httpx (no SDK).

`stream_message()` yields events while the model is still writing:
    {"type": "text_delta", "text": "..."}        as text arrives
    {"type": "tool_use_start", "id", "name"}      when the model starts a tool call
    {"type": "message", "message": {...}}         last: the full assistant message + usage + timings

The same interface is implemented by `ScriptedLLM`, a fake model used by tests and offline evals.
"""

import asyncio
import json
import time
from typing import AsyncIterator, Protocol

import httpx

from . import config

RETRY_STATUS = {429, 500, 502, 503, 529}


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    model: str
    def stream_message(self, *, system: str, messages: list, tools: list) -> AsyncIterator[dict]: ...


def with_cache_breakpoint(messages: list) -> list:
    """A copy of messages with a cache marker on the last block (the conversation itself is never changed)."""
    if not messages:
        return messages
    out = list(messages)
    last = dict(out[-1])
    content = last["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    content = [dict(b) for b in content]
    for b in reversed(content):
        if b.get("type") in ("text", "tool_result", "tool_use", "image", "document") and \
                not (b.get("type") == "text" and not b.get("text")):
            b["cache_control"] = {"type": "ephemeral"}
            break
    last["content"] = content
    out[-1] = last
    return out


class AnthropicLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None, max_tokens: int | None = None):
        self.api_key = api_key or config.ANTHROPIC_API_KEY
        self.model = model or config.MODEL
        self.max_tokens = max_tokens or config.MAX_TOKENS

    async def stream_message(self, *, system: str, messages: list, tools: list) -> AsyncIterator[dict]:
        if not self.api_key:
            raise LLMError("ANTHROPIC_API_KEY is not set. Put it in backend/.env (see .env.example).")
        body = {
            "model": self.model, "max_tokens": self.max_tokens, "stream": True,
            # Two cache breakpoints. 1: the unchanging tool list + system prompt. 2: the end of the conversation,
            # so the next step re-reads everything so far (job post, resume chunks, earlier tool results) at the
            # cache price (5% of normal input) instead of paying full price again on every step.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "tools": tools, "messages": with_cache_breakpoint(messages),
        }
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}

        for attempt in range(4):
            started = time.perf_counter()
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=15)) as client:
                    async with client.stream("POST", config.ANTHROPIC_API_URL, json=body, headers=headers) as resp:
                        if resp.status_code in RETRY_STATUS and attempt < 3:
                            await resp.aread()
                            await asyncio.sleep(2 ** attempt)
                            continue
                        if resp.status_code != 200:
                            detail = (await resp.aread()).decode("utf-8", "replace")
                            raise LLMError(f"API error {resp.status_code}: {detail[:500]}")
                        async for event in _parse_stream(resp, started):
                            yield event
                        return
            except httpx.TransportError as err:
                if attempt < 3:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise LLMError(f"Network error talking to the API: {err}") from None


async def _parse_stream(resp: httpx.Response, started: float) -> AsyncIterator[dict]:
    """Turn the SSE stream into our events and rebuild the full message as it goes."""
    message: dict = {"content": [], "usage": {}}
    blocks: dict[int, dict] = {}
    partial_json: dict[int, str] = {}
    ttft_ms = None

    async for line in resp.aiter_lines():
        if not line.startswith("data:"):
            continue
        data = json.loads(line[5:].strip())
        kind = data.get("type")

        if kind == "message_start":
            message.update({k: v for k, v in data["message"].items() if k != "content"})
            message["usage"] = dict(data["message"].get("usage", {}))
        elif kind == "content_block_start":
            block = dict(data["content_block"])
            blocks[data["index"]] = block
            if block["type"] == "tool_use":
                partial_json[data["index"]] = ""
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - started) * 1000
                yield {"type": "tool_use_start", "id": block["id"], "name": block["name"]}
        elif kind == "content_block_delta":
            delta, idx = data["delta"], data["index"]
            if delta["type"] == "text_delta":
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - started) * 1000
                blocks[idx]["text"] = blocks[idx].get("text", "") + delta["text"]
                yield {"type": "text_delta", "text": delta["text"]}
            elif delta["type"] == "input_json_delta":
                partial_json[idx] = partial_json.get(idx, "") + delta["partial_json"]
            elif delta["type"] == "thinking_delta":
                blocks[idx]["thinking"] = blocks[idx].get("thinking", "") + delta["thinking"]
            elif delta["type"] == "signature_delta":
                blocks[idx]["signature"] = delta["signature"]
        elif kind == "content_block_stop":
            idx = data["index"]
            if idx in partial_json:
                raw = partial_json.pop(idx)
                blocks[idx]["input"] = json.loads(raw) if raw else blocks[idx].get("input", {})
        elif kind == "message_delta":
            message.update(data.get("delta", {}))
            message["usage"].update(data.get("usage", {}))
        elif kind == "error":
            raise LLMError(f"Stream error: {data.get('error')}")
        # ping, message_stop and unknown future event types are ignored on purpose.

    # A strict tool call can arrive without a content_block_stop: finish any open JSON.
    for idx, raw in partial_json.items():
        blocks[idx]["input"] = json.loads(raw) if raw else blocks[idx].get("input", {})

    message["content"] = [blocks[i] for i in sorted(blocks)]
    message["latency_ms"] = (time.perf_counter() - started) * 1000
    message["ttft_ms"] = ttft_ms
    yield {"type": "message", "message": message}


class ScriptedLLM:
    """A fake model that replays prepared responses. Each response is a dict with
    'content' (list of blocks) and 'stop_reason', or a callable(messages, tools) -> that dict."""

    def __init__(self, responses, model: str = "claude-sonnet-5-5"):
        self.responses = list(responses)
        self.model = model
        self.calls: list[dict] = []

    async def stream_message(self, *, system: str, messages: list, tools: list) -> AsyncIterator[dict]:
        self.calls.append({"system": system, "messages": json.loads(json.dumps(messages)), "tools": tools})
        if not self.responses:
            raise LLMError("ScriptedLLM ran out of responses")
        nxt = self.responses.pop(0)
        resp = nxt(messages, tools) if callable(nxt) else nxt
        started = time.perf_counter()
        for block in resp["content"]:
            if block["type"] == "text":
                for word in block["text"].split(" "):
                    yield {"type": "text_delta", "text": word + " "}
                    await asyncio.sleep(0)
            elif block["type"] == "tool_use":
                yield {"type": "tool_use_start", "id": block["id"], "name": block["name"]}
        out_tokens = sum(len(json.dumps(b)) // 4 for b in resp["content"])
        in_tokens = len(json.dumps(messages)) // 4 + len(system) // 4
        yield {"type": "message", "message": {
            "role": "assistant", "model": self.model, "content": resp["content"],
            "stop_reason": resp.get("stop_reason", "end_turn"),
            "usage": resp.get("usage", {"input_tokens": in_tokens, "output_tokens": out_tokens}),
            "latency_ms": (time.perf_counter() - started) * 1000 + 5, "ttft_ms": 2.0,
        }}
