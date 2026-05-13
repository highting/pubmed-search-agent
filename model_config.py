import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def _clean_env_value(value):
    if value is None:
        return None
    value = value.strip().strip('"').strip("'")
    return value or None


def _looks_like_placeholder(value):
    if not value:
        return True
    lowered = value.lower()
    return any(marker in value for marker in ("填入", "濉")) or lowered in {
        "api",
        "key",
        "your-api-key",
        "your_api_key",
    }


def _read_codex_config():
    config_path = Path.home() / ".codex" / "config.toml"
    values = {}
    if not config_path.exists():
        return values

    for line in config_path.read_text(encoding="utf-8").splitlines():
        match = re.match(r'\s*(model|base_url)\s*=\s*"(.*)"\s*$', line)
        if match:
            values[match.group(1)] = match.group(2)
    return values


def _read_codex_api_key():
    auth_path = Path.home() / ".codex" / "auth.json"
    if not auth_path.exists():
        return None
    try:
        data = json.loads(auth_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return _clean_env_value(data.get("OPENAI_API_KEY"))


def _sdk_base_url(base_url):
    if not base_url:
        return None
    base_url = base_url.rstrip("/")
    return base_url if base_url.endswith("/v1") else base_url + "/v1"


def _use_responses_api(base_url):
    mode = _clean_env_value(os.getenv("LLM_API_MODE"))
    if mode:
        return mode.lower() == "responses"
    return "goldennuo.site" in (base_url or "")


def get_chat_model(streaming=False):
    load_dotenv()
    codex_config = _read_codex_config()

    model = _clean_env_value(os.getenv("LLM_MODEL_ID")) or codex_config.get("model") or "gpt-5.5"
    base_url = _clean_env_value(os.getenv("LLM_BASE_URL")) or codex_config.get("base_url")
    api_key = _clean_env_value(os.getenv("LLM_API_KEY")) or _clean_env_value(os.getenv("OPENAI_API_KEY"))

    if _looks_like_placeholder(api_key):
        api_key = _read_codex_api_key()
        model = codex_config.get("model") or model
        base_url = codex_config.get("base_url") or base_url

    if not api_key:
        raise RuntimeError("No LLM API key found. Set LLM_API_KEY or OPENAI_API_KEY.")
    if not base_url:
        raise RuntimeError("No LLM base URL found. Set LLM_BASE_URL or configure Codex base_url.")

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=_sdk_base_url(base_url),
        temperature=0,
        streaming=streaming,
        use_responses_api=_use_responses_api(base_url),
    )
