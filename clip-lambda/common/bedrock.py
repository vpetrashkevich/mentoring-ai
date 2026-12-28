"""The only door to Amazon Bedrock: every model call of the project goes through the Bedrock object.

- One object per process (singleton). Its client comes from common/aws.py, so the credentials are read at the first
  call and, if they fail, read again and the call is repeated once (see there).
- Calls are async (`await Bedrock().converse(...)`); `converse_sync` is for the sync handlers.
"""

import asyncio
import json
import os
import re
import threading

from common import aws, config


def json_object(text: str) -> dict:
    """The first {...} in the model's answer as a dict. Raises ValueError if there is none or it is not JSON."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON in the model answer: {text[:100]!r}")
    return json.loads(match.group(0))


class Bedrock:
    _instance = None
    _creation = threading.Lock()

    def __new__(cls):
        with cls._creation:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._client = aws.client("bedrock-runtime", os.environ.get("BEDROCK_REGION"), read_timeout=60)
                cls._instance = instance
            return cls._instance

    def _call(self, content: list[dict], max_tokens: int, temperature: float | None) -> str:
        settings = {"maxTokens": max_tokens} | ({} if temperature is None else {"temperature": temperature})
        reply = self._client.converse(modelId=config.FALLBACK_MODEL_ID,
                                      messages=[{"role": "user", "content": content}], inferenceConfig=settings)
        return reply["output"]["message"]["content"][0]["text"]

    async def converse(self, content: list[dict], max_tokens: int, temperature: float | None = None) -> str:
        """One user message (text and image blocks of the Converse API) to the model; returns the answer text."""
        if not config.FALLBACK_MODEL_ID:
            raise RuntimeError("FALLBACK_MODEL_ID is not set: Bedrock is off")
        return await asyncio.to_thread(self._call, content, max_tokens, temperature)

    def ask_text(self, prompt: str) -> str:
        """One text-only question (no photos are sent); the answer is as repeatable as the model allows."""
        return self.converse_sync([{"text": prompt}], max_tokens=400, temperature=0)

    def converse_sync(self, content: list[dict], max_tokens: int, temperature: float | None = None) -> str:
        """For the sync handlers (own event loop per call): do not call it from inside a running event loop."""
        return asyncio.run(self.converse(content, max_tokens, temperature))
