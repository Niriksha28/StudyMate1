import os
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    # If python-dotenv isn't available, environment variables must be set externally
    pass


def get_env(name: str, default: Optional[str] = None) -> Optional[str]:
    return os.getenv(name, default)


def get_huggingface_token() -> Optional[str]:
    return (
        get_env("HUGGINGFACE_API_TOKEN")
        or get_env("HF_API_TOKEN")
        or get_env("HUGGINGFACE_HUB_TOKEN")
    )



