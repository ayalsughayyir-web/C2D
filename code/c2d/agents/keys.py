"""API keys for the hosted open-weight LLM backend: read from environment variables only.

Environment variables: GROQ_API_KEY, CEREBRAS_API_KEY. For convenience on the experiment laptop, if C2D_ENV_FILE points to a
dotenv-style file outside this repository, its KEY=VALUE lines are loaded into the process environment (never written
anywhere, never logged). A key value is never printed, logged or stored in a run directory."""
from __future__ import annotations

import os
import re
from pathlib import Path

PROVIDERS = {
    "groq": {"env": "GROQ_API_KEY", "base_url": "https://api.groq.com/openai/v1"},
    "cerebras": {"env": "CEREBRAS_API_KEY", "base_url": "https://api.cerebras.ai/v1"},
    "poe": {"env": "POE_API_KEY", "base_url": "https://api.poe.com/v1"},
}

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def load_env_file(path: str | os.PathLike | None = None) -> list[str]:
    """Load KEY=VALUE lines of a dotenv file into os.environ (existing variables win). Returns the NAMES loaded."""
    path = path or os.environ.get("C2D_ENV_FILE")
    if not path or not Path(path).is_file():
        return []
    names = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = _LINE.match(line)
        if m and m.group(2):
            k, v = m.group(1), m.group(2).strip("\"'")
            if k not in os.environ:
                os.environ[k] = v
                names.append(k)
    return names


def get_key(provider: str) -> str:
    load_env_file()
    env = PROVIDERS[provider]["env"]
    v = os.environ.get(env)
    if not v:
        raise RuntimeError(f"environment variable {env} is not set (provider {provider})")
    return v


def redact(text: str) -> str:
    """Remove any key value of a configured provider from a string (used before anything is logged)."""
    for p in PROVIDERS.values():
        v = os.environ.get(p["env"])
        if v:
            text = text.replace(v, "<redacted>")
    return text
