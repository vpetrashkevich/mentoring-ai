"""The only door to Amazon Bedrock: every model call of the project goes through the Bedrock object.

- One object per process (singleton). Its client comes from common/aws.py, so the credentials are read at the first
  call and, if they fail, read again and the call is repeated once (see there).
- Calls are async (`await Bedrock().converse(...)`); `converse_sync` is for the sync handlers.
"""

import asyncio
import os
import threading

from common import aws, config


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

    def _call(self, content: list[dict], max_tokens: int, temperature: float | None, model_id: str) -> str:
        settings = {"maxTokens": max_tokens} | ({} if temperature is None else {"temperature": temperature})
        reply = self._client.converse(modelId=model_id,
                                      messages=[{"role": "user", "content": content}], inferenceConfig=settings)
        return reply["output"]["message"]["content"][0]["text"]

    async def converse(self, content: list[dict], max_tokens: int, temperature: float | None = None,
                       model_id: str | None = None) -> str:
        """One user message (text and image blocks of the Converse API) to the model; returns the answer text.
        Without model_id the model of the project (FALLBACK_MODEL_ID) answers; if that is not set, Bedrock is off."""
        model_id = model_id or config.FALLBACK_MODEL_ID
        if not model_id:
            raise RuntimeError("FALLBACK_MODEL_ID is not set: Bedrock is off")
        return await asyncio.to_thread(self._call, content, max_tokens, temperature, model_id)

    def ask_text(self, prompt: str, model_id: str | None = None) -> str:
        """One text-only question (no photos are sent); the answer is as repeatable as the model allows."""
        return self.converse_sync([{"text": prompt}], max_tokens=400, temperature=0, model_id=model_id)

    def converse_sync(self, content: list[dict], max_tokens: int, temperature: float | None = None,
                      model_id: str | None = None) -> str:
        """For the sync handlers (own event loop per call): do not call it from inside a running event loop."""
        return asyncio.run(self.converse(content, max_tokens, temperature, model_id))
