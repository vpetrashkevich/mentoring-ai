"""The only door to Amazon Bedrock: every call of the project goes through the Bedrock object.

- One object per process (singleton); the boto3 client is created at its first use, not at import.
- Calls are async (`await Bedrock().converse(...)`); `converse_sync` is for the sync handlers.
- The credentials are read when the client is created. If a call fails because of them (none found, token expired,
  signature rejected), the object is initialised again once (the .env file is read again over the environment, a new
  boto3 session finds the credentials again) and the call is repeated. Any other error is raised as it is.
"""

import asyncio
import logging
import os
import threading
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, CredentialRetrievalError, NoCredentialsError
from dotenv import load_dotenv

from common import config

logger = logging.getLogger(__name__)

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"   # local runs only; in AWS the file does not exist
CREDENTIAL_ERRORS = {"ExpiredToken", "ExpiredTokenException", "RequestExpired", "UnrecognizedClientException",
                     "InvalidClientTokenId", "InvalidSignatureException"}


def credentials_failed(error: Exception) -> bool:
    if isinstance(error, (NoCredentialsError, CredentialRetrievalError)):
        return True
    return isinstance(error, ClientError) and error.response.get("Error", {}).get("Code") in CREDENTIAL_ERRORS


class Bedrock:
    _instance = None
    _creation = threading.Lock()

    def __new__(cls):
        with cls._creation:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._lock = threading.RLock()
                instance._client = None
                cls._instance = instance
            return cls._instance

    def initialize(self, reload_env: bool = False) -> None:
        """Create the client. With reload_env the .env file is read again and wins over the old environment values."""
        with self._lock:
            if reload_env:
                load_dotenv(ENV_FILE, override=True)
            session = boto3.Session()   # looks for the credentials again: environment, profile files, task or function role
            self._client = session.client(
                "bedrock-runtime", region_name=os.environ.get("BEDROCK_REGION") or os.environ.get("AWS_REGION"),
                config=Config(read_timeout=60, retries={"mode": "standard", "max_attempts": 3}))

    def _call(self, content: list[dict], max_tokens: int, temperature: float | None) -> str:
        with self._lock:   # threads that arrive together must not create one client each
            if self._client is None:
                self.initialize()
        settings = {"maxTokens": max_tokens} | ({} if temperature is None else {"temperature": temperature})
        reply = self._client.converse(modelId=config.FALLBACK_MODEL_ID,
                                      messages=[{"role": "user", "content": content}], inferenceConfig=settings)
        return reply["output"]["message"]["content"][0]["text"]

    async def converse(self, content: list[dict], max_tokens: int, temperature: float | None = None) -> str:
        """One user message (text and image blocks of the Converse API) to the model; returns the answer text."""
        if not config.FALLBACK_MODEL_ID:
            raise RuntimeError("FALLBACK_MODEL_ID is not set: Bedrock is off")
        try:
            return await asyncio.to_thread(self._call, content, max_tokens, temperature)
        except Exception as error:
            if not credentials_failed(error):
                raise
            logger.warning("Bedrock credentials failed (%s), initialising again", type(error).__name__)
        await asyncio.to_thread(self.initialize, True)
        return await asyncio.to_thread(self._call, content, max_tokens, temperature)

    def converse_sync(self, content: list[dict], max_tokens: int, temperature: float | None = None) -> str:
        """For the sync handlers (own event loop per call): do not call it from inside a running event loop."""
        return asyncio.run(self.converse(content, max_tokens, temperature))
