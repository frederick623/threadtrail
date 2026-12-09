"""Accept whatever the host already has: a client object, a plain function, or a local model path."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .ports import Embedder, JsonLLM


def parse_json_reply(reply: Any) -> Any:
    """Parse a model reply that may wrap its JSON in prose or a code fence."""
    if not isinstance(reply, str):
        return reply
    text = reply.strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if 0 <= start < end:
            try:
                return json.loads(text[start : end + 1])
            except ValueError:
                continue
    raise ValueError(f"LLM reply is not JSON: {text[:200]!r}")


class CallableLLM:
    """Wrap `fn(messages) -> str | dict`, sync or async. `messages` uses the chat format of role/content dicts."""

    def __init__(self, fn: Callable[[list[dict[str, str]]], Any]) -> None:
        self._fn = fn

    async def complete_json(self, task: str, messages: list[dict[str, str]], json_schema: dict[str, Any]) -> Any:
        # A plain function cannot enforce a schema, so state it in the prompt.
        contract = f"Reply with one JSON object matching this JSON Schema:\n{json.dumps(json_schema)}"
        if messages and messages[0].get("role") == "system":
            prompt = [{**messages[0], "content": f"{messages[0]['content']}\n{contract}"}, *messages[1:]]
        else:
            prompt = [{"role": "system", "content": contract}, *messages]
        if inspect.iscoroutinefunction(self._fn):
            reply = await self._fn(prompt)
        else:
            reply = await asyncio.to_thread(self._fn, prompt)
            if inspect.isawaitable(reply):
                reply = await reply
        return parse_json_reply(reply)


class CallableEmbedder:
    """Wrap `fn(texts) -> vectors`, sync or async; array results are converted to lists."""

    def __init__(self, fn: Callable[[list[str]], Any]) -> None:
        self._fn = fn
        self.model_name = f"{getattr(fn, '__module__', '')}.{getattr(fn, '__qualname__', type(fn).__qualname__)}"

    def embed(self, texts: list[str], *, is_query: bool = False) -> Any:
        vectors = self._fn(texts)
        if inspect.isawaitable(vectors):
            return self._convert_later(vectors)
        return self._convert(vectors)

    async def _convert_later(self, pending: Any) -> list[list[float]]:
        return self._convert(await pending)

    @staticmethod
    def _convert(vectors: Any) -> list[list[float]]:
        if hasattr(vectors, "tolist"):
            vectors = vectors.tolist()
        return [[float(x) for x in v] for v in vectors]


def as_llm(llm: Any) -> JsonLLM | None:
    """None, a `complete_json` client, a `fn(messages)`, or the path of a local GGUF file."""
    if llm is None or hasattr(llm, "complete_json"):
        return llm
    if isinstance(llm, (str, Path)):
        from .local import LlamaCppLLM

        return LlamaCppLLM(llm)
    if callable(llm):
        return CallableLLM(llm)
    raise TypeError("llm must provide complete_json(), be a callable taking chat messages, or be a GGUF path")


def embedder_identity(embedder: Embedder | None) -> str | None:
    """Name the vector space: `model_name` (and `dim`) when the client exposes them, else its class."""
    if embedder is None:
        return None
    name = getattr(embedder, "model_name", None) or f"{type(embedder).__module__}.{type(embedder).__qualname__}"
    dim = getattr(embedder, "dim", None)
    return f"{name}:{dim}" if dim else str(name)


def as_embedder(embedder: Any) -> Embedder | None:
    """None, an `embed` client, a `fn(texts)`, or the path of a local Sentence Transformers directory."""
    if embedder is None or hasattr(embedder, "embed"):
        return embedder
    if isinstance(embedder, (str, Path)):
        from .local import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(embedder)
    if callable(embedder):
        return CallableEmbedder(embedder)
    raise TypeError("embedder must provide embed(), be a callable taking a list of texts, or be a model directory")
