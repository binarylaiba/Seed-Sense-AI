"""Thin client for the SeedSense backend API. Every call the dashboard makes goes through here."""

import os
from typing import Literal

import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


def _configured_backend_url() -> str:
    backend_url = os.getenv("BACKEND_URL")
    if backend_url:
        return backend_url.rstrip("/")
    try:
        return st.secrets["BACKEND_URL"].rstrip("/")
    except (KeyError, StreamlitSecretNotFoundError):
        return "http://127.0.0.1:8000"


BACKEND_URL = _configured_backend_url()
TIMEOUT = float(os.getenv("BACKEND_TIMEOUT_SECONDS", "120"))


class ApiError(Exception):
    """A readable error from the backend (or from failing to reach it)."""


def _detail(resp: requests.Response) -> str:
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text or resp.reason
    if isinstance(detail, dict):
        return detail.get("message") or str(detail)
    if isinstance(detail, list):  # FastAPI validation errors
        return "; ".join(d.get("msg", str(d)) for d in detail)
    return str(detail)


def _request(method: str, path: str, **kwargs) -> requests.Response:
    try:
        resp = requests.request(method, f"{BACKEND_URL}{path}", timeout=TIMEOUT, **kwargs)
    except requests.ConnectionError:
        raise ApiError(f"Cannot reach the backend at {BACKEND_URL}. Is it running?")
    except requests.Timeout:
        raise ApiError("The backend took too long to respond.")
    if resp.status_code >= 400:
        raise ApiError(f"{_detail(resp)} (HTTP {resp.status_code})")
    return resp


def health() -> dict:
    return _request("GET", "/health").json()


def upload(files: list[tuple[str, bytes, str | None]]) -> dict:
    """files: (filename, content, mime type). Returns {"images": [...], "rejected": [...]}.
    If every file is rejected the backend answers 400; that comes back here as
    an empty "images" list so the page can show each reason."""
    payload = [("files", (name, data, mime or "application/octet-stream")) for name, data, mime in files]
    try:
        resp = requests.post(f"{BACKEND_URL}/upload", files=payload, timeout=TIMEOUT)
    except requests.ConnectionError:
        raise ApiError(f"Cannot reach the backend at {BACKEND_URL}. Is it running?")
    if resp.status_code == 400:
        detail = resp.json().get("detail", {})
        if isinstance(detail, dict) and "rejected" in detail:
            return {"images": [], "rejected": detail["rejected"]}
    if resp.status_code >= 400:
        raise ApiError(f"{_detail(resp)} (HTTP {resp.status_code})")
    return resp.json()


def inspect(image_id: int) -> dict:
    return _request("POST", "/inspect", json={"image_id": image_id}).json()


def review(
    inspection_id: int,
    reviewer: str,
    decision: Literal["approve", "override"],
    final_category: str | None = None,
    comment: str | None = None,
) -> dict:
    return _request(
        "POST",
        f"/review/{inspection_id}",
        json={
            "reviewer": reviewer,
            "decision": decision,
            "final_category": final_category,
            "comment": comment,
        },
    ).json()


def start_batch(image_ids: list[int], name: str | None) -> dict:
    return _request("POST", "/batch", json={"image_ids": image_ids, "name": name or None}).json()


def list_batches(limit: int = 100) -> list[dict]:
    return _request("GET", "/batch", params={"limit": limit}).json()


def get_batch(batch_id: int) -> dict:
    return _request("GET", f"/batch/{batch_id}").json()


def create_report(batch_id: int) -> dict:
    return _request("POST", f"/report/{batch_id}").json()


def get_report(batch_id: int) -> dict | None:
    try:
        return _request("GET", f"/report/{batch_id}").json()
    except ApiError as exc:
        if "HTTP 404" in str(exc):
            return None
        raise


def image_bytes(image_id: int) -> bytes:
    return _request("GET", f"/images/{image_id}").content
