"""Single-command / Streamlit Community Cloud entrypoint (runs FastAPI + Streamlit together)."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import uvicorn

from src.backend.main import create_app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@st.cache_resource(show_spinner=False)
def ensure_embedded_backend() -> str:
    """Start the FastAPI backend once per process in a background daemon thread."""
    configured = os.environ.get("BACKEND_URL", "").strip()
    if configured:
        return configured.rstrip("/")

    port = _find_free_port()
    backend_url = f"http://127.0.0.1:{port}"
    application = create_app()
    config = uvicorn.Config(
        application,
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    # Signal handlers cannot be installed from a non-main thread.
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    thread = threading.Thread(
        target=server.run,
        name="embedded-fastapi-backend",
        daemon=True,
    )
    thread.start()

    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        try:
            with urlopen(f"{backend_url}/health", timeout=1) as response:
                if response.status == 200:
                    break
        except (URLError, OSError):
            time.sleep(0.15)

    os.environ["BACKEND_URL"] = backend_url
    return backend_url


def main() -> None:
    backend_url = ensure_embedded_backend()
    os.environ["BACKEND_URL"] = backend_url
    from app.streamlit_app import run

    run()


if __name__ == "__main__":
    main()
