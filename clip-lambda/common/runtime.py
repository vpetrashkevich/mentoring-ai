"""What every entry point does at start: set up logging and check the mandatory environment variables."""

import logging
import os


def setup_logging(level: str, format: str | None = None) -> None:
    """Set the log level (with a format, also add a console handler) and keep botocore and urllib3 quiet:
    at DEBUG they print every signed AWS request, including the temporary access token."""
    if format:
        logging.basicConfig(level=level, format=format)
    else:
        logging.getLogger().setLevel(level)   # Lambda already has its handler
    for noisy in ("botocore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def require(*names: str) -> None:
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")
