"""Opt-in local inference. Importing ThreadTrail does not load a model or require either backend."""

import asyncio
import json
from pathlib import Path
from threading import Lock
from typing import Any


class SentenceTransformerEmbedder:
    """Run an already downloaded Sentence Transformers model locally; never fetch weights."""

    def __init__(self, model_path: str | Path) -> None:
        path = Path(model_path).resolve(strict=True)
        if not path.is_dir():
            raise ValueError("Expected a local Sentence Transformers model directory")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Install the threadtrail[embeddings] extra for local semantic retrieval") from exc
        self._model = SentenceTransformer(str(path), local_files_only=True, trust_remote_code=False)
        self.model_name = str(path)

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        return self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


class LlamaCppLLM:
    """JsonLLM adapter for an on-disk, instruction-tuned GGUF model with a chat template."""

    def __init__(self, model_path: str | Path, *, n_ctx: int = 8192) -> None:
        path = Path(model_path).resolve(strict=True)
        if not path.is_file():
            raise ValueError("Expected a local GGUF model file")
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ImportError("Install the threadtrail[llm] extra for local GGUF inference") from exc
        self._model = Llama(model_path=str(path), n_ctx=n_ctx, verbose=False)
        self._lock = Lock()

    async def complete_json(self, task: str, messages: list[dict[str, str]], json_schema: dict[str, Any]) -> Any:
        def complete() -> Any:
            with self._lock:
                reply = self._model.create_chat_completion(messages=messages, temperature=0,
                                                           response_format={"type": "json_object", "schema": json_schema})
            return json.loads(reply["choices"][0]["message"]["content"])

        return await asyncio.to_thread(complete)
