"""What decides if an AWS call failed because of the credentials, and how they are read again."""

from pathlib import Path

from botocore.exceptions import (
    ClientError,
    CredentialRetrievalError,
    NoCredentialsError,
)
from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"   # local runs only; in AWS the file does not exist
CREDENTIAL_ERRORS = {"ExpiredToken", "ExpiredTokenException", "RequestExpired", "UnrecognizedClientException",
                     "InvalidClientTokenId", "InvalidSignatureException"}


def credentials_failed(error: Exception) -> bool:
    if isinstance(error, (NoCredentialsError, CredentialRetrievalError)):
        return True
    return isinstance(error, ClientError) and error.response.get("Error", {}).get("Code") in CREDENTIAL_ERRORS


def reload_env() -> None:
    """Read the .env file again; its values win over the old environment."""
    load_dotenv(ENV_FILE, override=True)
