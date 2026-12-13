"""The only place the backend talks to the agents (Member 3's code).

Contract the agents package is expected to provide:

    from agents import run_inspection, generate_report

    run_inspection(image_path: str) -> dict
        {
          "category":     "ND" | "LD" | "MD" | "HD",
          "confidence":   float between 0 and 1,
          "reasoning":    str,
          "needs_review": bool   (optional; the backend also applies its own rule)
        }

    generate_report(summary: dict) -> str
        `summary` is the batch summary built by build_batch_summary() in main.py.
        Returns the report text (markdown).

Until that package exists, a mock is used (AGENT_MODE=auto or mock), so the
API and the frontend can be built and tested without Groq.
"""

import hashlib
import logging
import time
from pathlib import Path
from typing import Any, Callable

from backend import config

log = logging.getLogger("seedsense.agents")

MOCK_MODEL = "mock-v1"


# -------------------------------------------------------------------- mocks

def _mock_run_inspection(image_path: str) -> dict:
    """Deterministic fake result: the same image always gets the same answer."""
    if config.MOCK_DELAY_SECONDS:
        time.sleep(config.MOCK_DELAY_SECONDS)
    digest = hashlib.sha256(Path(image_path).read_bytes()).digest()
    category = config.CATEGORIES[digest[0] % len(config.CATEGORIES)]
    confidence = round(0.40 + (digest[1] / 255) * 0.55, 2)  # 0.40 – 0.95
    return {
        "category": category,
        "confidence": confidence,
        "reasoning": (
            f"MOCK RESULT – not a real analysis. Placeholder prediction "
            f"'{category}' ({config.CATEGORY_NAMES[category]}) until the agents are connected."
        ),
        "needs_review": False,
    }


def _mock_generate_report(summary: dict) -> str:
    dist = summary["distribution"]
    lines = [
        f"# Seed Quality Inspection Report – Batch {summary['batch_id']}",
        "",
        "> MOCK REPORT – generated without the report agent. Image analysis is "
        "experimental and is not a validated X-ray damage classifier.",
        "",
        f"- Images inspected: {summary['total_images']}",
        f"- Failed inspections: {summary['failed']}",
        f"- Awaiting human review: {summary['pending_review']}",
        f"- Average confidence: {summary['average_confidence']}",
        "",
        "## Damage distribution",
        "",
        "| Category | Count | Percent |",
        "|---|---|---|",
    ]
    for code in config.CATEGORIES:
        d = dist[code]
        lines.append(f"| {code} – {config.CATEGORY_NAMES[code]} | {d['count']} | {d['percent']}% |")
    pending = [c for c in summary["uncertain_cases"] if c["status"] in ("pending_review", "failed")]
    reviewed = [c for c in summary["uncertain_cases"] if c["status"] in ("approved", "overridden")]
    if pending:
        lines += ["", "## Still awaiting human review", ""]
        for c in pending:
            lines.append(
                f"- Inspection {c['inspection_id']} ({c['filename']}): "
                f"{c['predicted_category'] or 'no prediction'} at confidence {c['confidence']} [{c['status']}]"
            )
    if reviewed:
        lines += ["", "## Uncertain cases resolved by a human", ""]
        for c in reviewed:
            lines.append(f"- Inspection {c['inspection_id']} ({c['filename']}): {c['status']}")
    return "\n".join(lines)


# ---------------------------------------------------------- agent selection

def _load_agents() -> tuple[Callable, Callable, str]:
    if config.AGENT_MODE == "mock":
        return _mock_run_inspection, _mock_generate_report, MOCK_MODEL
    try:
        from agents import generate_report, run_inspection  # type: ignore[import-not-found]
    except Exception as exc:  # ImportError, or the agents failing to set up
        if config.AGENT_MODE == "real":
            raise RuntimeError(f"AGENT_MODE=real but the agents package failed to load: {exc}")
        log.warning("Agents package not available (%s); using mock agents.", exc)
        return _mock_run_inspection, _mock_generate_report, MOCK_MODEL
    log.info("Using real agents package.")
    return run_inspection, generate_report, "agents"


_run_inspection, _generate_report, MODEL_NAME = _load_agents()
USING_MOCK = MODEL_NAME == MOCK_MODEL


def _with_retries(fn: Callable, *args: Any) -> Any:
    attempts = config.AGENT_MAX_RETRIES + 1
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args)
        except Exception as exc:
            if attempt == attempts:
                raise
            wait = config.AGENT_RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
            log.warning("Agent call failed (attempt %d/%d): %s; retrying in %.1fs",
                        attempt, attempts, exc, wait)
            time.sleep(wait)


# --------------------------------------------------------------- public API

def inspect_image(image_path: str) -> dict:
    """Run the inspection agent on one image and normalize its answer.

    Returns: category (or None), confidence (or None), reasoning, needs_review, model.
    Raises if the agent keeps failing after retries.
    """
    raw = _with_retries(_run_inspection, image_path)
    if not isinstance(raw, dict):
        raw = {}

    category = str(raw.get("category", "")).strip().upper() or None
    if category not in config.CATEGORIES:
        category = None

    try:
        confidence = float(raw.get("confidence"))
        confidence = round(min(max(confidence, 0.0), 1.0), 4)
    except (TypeError, ValueError):
        confidence = None

    needs_review = (
        bool(raw.get("needs_review"))
        or category is None
        or confidence is None
        or confidence < config.REVIEW_CONFIDENCE_THRESHOLD
    )
    return {
        "category": category,
        "confidence": confidence,
        "reasoning": raw.get("reasoning"),
        "needs_review": needs_review,
        "model": MODEL_NAME,
    }


def write_report(summary: dict) -> str:
    text = _with_retries(_generate_report, summary)
    return text if isinstance(text, str) else str(text)
