import os
from dotenv import load_dotenv

load_dotenv()


def get_openai_api_key() -> str:
    return (os.getenv("OPENAI_API_KEY") or "").strip()


def has_openai_api_key() -> bool:
    return bool(get_openai_api_key())


OPENAI_API_KEY = get_openai_api_key()