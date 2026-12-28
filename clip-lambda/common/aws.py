"""The single point where the project makes AWS clients.

`aws.client("s3vectors", region=..., max_attempts=10)` returns a client that is made at its first use (not at import)
and cached per service and settings, so a module and its neighbours share one client.

The credentials are read when the session is made. If a call fails because of them (none found, token expired,
signature rejected), the Aws object is initialised again once: the .env file is read again over the environment, a new
boto3 session finds the credentials again, every client is made again, and the call is repeated. Any other error is
raised as it is. Limit: a paginator or a waiter taken from a client keeps the old client, only direct calls are retried.
The demo gateway is the exception: it is a single-file Lambda and uses boto3 directly.
"""

import logging
import threading
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import (
    ClientError,
    CredentialRetrievalError,
    NoCredentialsError,
)
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"   # local runs only; in AWS the file does not exist
CREDENTIAL_ERRORS = {"ExpiredToken", "ExpiredTokenException", "RequestExpired", "UnrecognizedClientException",
                     "InvalidClientTokenId", "InvalidSignatureException"}


def credentials_failed(error: Exception) -> bool:
    if isinstance(error, (NoCredentialsError, CredentialRetrievalError)):
        return True
    return isinstance(error, ClientError) and error.response.get("Error", {}).get("Code") in CREDENTIAL_ERRORS


class Aws:
    _instance = None
    _creation = threading.Lock()

    def __new__(cls):
        with cls._creation:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._lock = threading.RLock()
                instance._session = None
                instance.generation = 0   # grows with every initialisation; a client of an older one is made again
                instance._clients = {}
                cls._instance = instance
            return cls._instance

    def session(self) -> boto3.Session:
        with self._lock:
            if self._session is None:
                self._session = boto3.Session()   # looks for the credentials: environment, profile files, task or function role
            return self._session

    def initialize(self, reload_env: bool = False) -> None:
        """Start again: with reload_env the .env file is read again and wins over the old environment values."""
        with self._lock:
            if reload_env:
                load_dotenv(ENV_FILE, override=True)
            self._session = None
            self.generation += 1

    def client(self, service: str, region: str | None = None, *, read_timeout: int | None = None,
               max_attempts: int = 3, signature_version: str | None = None) -> "Client":
        key = (service, region, read_timeout, max_attempts, signature_version)
        with self._lock:
            if key not in self._clients:
                settings = {"retries": {"mode": "standard", "max_attempts": max_attempts}}
                if read_timeout:
                    settings["read_timeout"] = read_timeout
                if signature_version:
                    settings["signature_version"] = signature_version
                self._clients[key] = Client(self, service, region, Config(**settings))
            return self._clients[key]


class Client:
    """Stands in for a boto3 client: the real one is made at the first call and again after an initialisation."""

    def __init__(self, owner: Aws, service: str, region: str | None, config: Config):
        self._owner, self._service, self._region, self._config = owner, service, region, config
        self._real, self._generation = None, -1

    def _current(self):
        owner = self._owner
        if self._real is None or self._generation != owner.generation:
            self._real = owner.session().client(self._service, region_name=self._region, config=self._config)
            self._generation = owner.generation
        return self._real

    def __getattr__(self, name: str):   # only for names the proxy does not have itself
        if name.startswith("_"):
            raise AttributeError(name)
        attribute = getattr(self._current(), name)
        if not callable(attribute):
            return attribute

        def call(*args, **kwargs):
            try:
                return attribute(*args, **kwargs)
            except Exception as error:
                if not credentials_failed(error):
                    raise
                logger.warning("AWS credentials failed for %s (%s), initialising again", self._service, type(error).__name__)
            self._owner.initialize(reload_env=True)
            return getattr(self._current(), name)(*args, **kwargs)
        return call


def client(service: str, region: str | None = None, **settings) -> Client:
    return Aws().client(service, region, **settings)
