"""The UI's only way to the assistant: HTTP calls to the FastAPI service (api/main.py).

The UI holds no model and imports nothing from `rag`, so it runs in its own small container and
shows that the API works for any client. API_URL says where the API is (compose sets it).
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")


class ApiError(Exception):
    """Something the user should read: the API is down, or it refused the request."""


@st.cache_resource
def client() -> httpx.Client:
    # An answer can take 30 s or more on a laptop, and longer while Ollama loads the model
    return httpx.Client(base_url=API_URL, timeout=httpx.Timeout(180, connect=5))


def call(method: str, path: str, **kwargs) -> dict | list:
    try:
        r = client().request(method, path, **kwargs)
    except httpx.ConnectError as error:
        raise ApiError(f"Can't reach the API at {API_URL}. Is it running?") from error
    except httpx.TimeoutException as error:
        raise ApiError("The API took too long to answer. Try again in a moment.") from error
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        if isinstance(detail, list):  # FastAPI's validation errors
            detail = "; ".join(d.get("msg", str(d)) for d in detail)
        raise ApiError(f"{detail} (HTTP {r.status_code})")
    return r.json()


@st.cache_data(ttl="30s", show_spinner=False)
def health() -> dict:
    return call("GET", "/health")


@st.cache_data(ttl="10m", show_spinner=False)
def procedures() -> list[dict]:
    return call("GET", "/procedures")


def ask(question: str) -> dict:
    return call("POST", "/ask", json={"question": question})


def check(actions: list[str], task: str, procedure_id: str | None) -> dict:
    body = {"actions": actions, "task": task, "procedure_id": procedure_id}
    return call("POST", "/check_procedure", json=body)
