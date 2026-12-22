"""Streamlit Community Cloud entrypoint (single-process, in-process RAG mode).

Reads secrets from ``st.secrets`` into environment variables (without hardcoding
any credentials or model IDs), caches the ``AppContainer`` across reruns, and
launches the same UI as ``src/enterprise_ai_knowledge_assistant/ui/app.py``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

# Ensure the `src/` package layout is importable without editable install
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from enterprise_ai_knowledge_assistant.api.dependencies import (  # noqa: E402
    AppContainer,
    build_container,
)
from enterprise_ai_knowledge_assistant.config import get_settings  # noqa: E402
from enterprise_ai_knowledge_assistant.logging_config import configure_logging  # noqa: E402
from enterprise_ai_knowledge_assistant.ui.app import main as render_ui  # noqa: E402
from enterprise_ai_knowledge_assistant.ui.local_client import (  # noqa: E402
    InProcessKnowledgeClient,
)


def _load_streamlit_secrets_into_env() -> None:
    """Propagate flat or nested ``st.secrets`` entries into ``os.environ`` safely."""
    try:
        secrets = st.secrets
    except Exception:
        return

    for key, value in secrets.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                env_name = f"{key}_{sub_key}".upper()
                os.environ.setdefault(env_name, str(sub_value))
        else:
            os.environ.setdefault(str(key).upper(), str(value))


@st.cache_resource(show_spinner="Initializing Enterprise AI Knowledge Assistant...")
def _get_container() -> AppContainer:
    _load_streamlit_secrets_into_env()
    get_settings.cache_clear()
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    return build_container(settings)


def main() -> None:
    container = _get_container()
    client = InProcessKnowledgeClient(container)
    render_ui(client=client)


if __name__ == "__main__":
    main()
