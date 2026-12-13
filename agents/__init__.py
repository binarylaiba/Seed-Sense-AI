from agents.report_agent import generate_report
from agents.inspection_agent import inspection_agent

__all__ = ["run_inspection", "generate_report"]


def run_inspection(image_path: str) -> dict:
    """
    Image classification is not connected yet.
    Unclassified images must be sent for human review.
    """

    return {
        "category": None,
        "confidence": None,
        "reasoning": (
            "Image classification is not connected yet. "
            "Human review is required."
        ),
        "needs_review": True,
    }