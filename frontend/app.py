"""SeedSense AI dashboard (Streamlit).

Run from the project root, with the backend already running:
    streamlit run frontend/app.py
"""

import io
import re
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from PIL import Image  # noqa: E402

import api_client as api  # noqa: E402
from api_client import ApiError  # noqa: E402

CATEGORIES = ["ND", "LD", "MD", "HD"]
CATEGORY_NAMES = {
    "ND": "No Damage",
    "LD": "Low Damage",
    "MD": "Medium Damage",
    "HD": "High Damage",
}
STATUS_LABELS = {
    "completed": "✅ Completed",
    "pending_review": "⚠️ Needs review",
    "approved": "👤 Approved",
    "overridden": "👤 Overridden",
    "failed": "❌ Failed",
}
ACCEPTED_TYPES = ["png", "jpg", "jpeg", "tif", "tiff", "bmp"]
BATCH_POLL_SECONDS = 1.5
BATCH_POLL_LIMIT_SECONDS = 15 * 60

# Chart colors (light surface; the app theme is fixed to light in .streamlit/config.toml)
CHART_SURFACE = "#ffffff"
CHART_SERIES = "#257de0"
CHART_TEXT = "#191919"
CHART_TEXT_MUTED = "#666666"
CHART_GRID = "#e6e6e6"

st.set_page_config(page_title="SeedSense AI", page_icon="🌱", layout="wide")
st.session_state.setdefault("selected_batch_id", None)
st.session_state.setdefault("last_single", None)
st.session_state.setdefault("last_batch_id", None)


# ------------------------------------------------------------------ helpers

def category_label(code: str | None) -> str:
    return f"{code} – {CATEGORY_NAMES[code]}" if code else "Unclassified"


def to_pil(data: bytes) -> Image.Image:
    """Open any upload (TIFF and 16-bit X-rays included) as something browsers can show."""
    img = Image.open(io.BytesIO(data))
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB") if img.mode in ("RGBA", "P", "CMYK") else img.convert("L")
    return img


@st.cache_data(show_spinner=False, max_entries=1000)
def thumbnail(image_id: int, size: int = 320) -> bytes:
    img = to_pil(api.image_bytes(image_id))
    img.thumbnail((size, size))
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def fmt_time(iso: str | None) -> str:
    if not iso:
        return "–"
    return datetime.fromisoformat(iso).astimezone().strftime("%d %b %Y, %H:%M")


def sidebar_status() -> None:
    with st.sidebar:
        st.markdown("### 🌱 SeedSense AI")
        st.caption("Canola seed X-ray inspection")
        try:
            h = api.health()
        except ApiError as exc:
            st.error(str(exc))
            return
        st.success("Backend connected", icon="🟢")
        if h["using_mock_agents"]:
            st.warning(
                "**Mock agents in use.** Results are placeholders, not real analysis.",
                icon="🧪",
            )
        st.caption(
            f"Results with confidence below **{h['review_confidence_threshold']:.0%}** "
            "are sent for human review."
        )
        st.divider()
        st.caption(
            "Image analysis is **experimental**: it is not a validated X-ray damage "
            "classifier. Uncertain cases always need a human decision."
        )


def result_card(inspection: dict, image: bytes | None) -> None:
    with st.container(border=True):
        left, right = st.columns([1, 2], gap="large")
        with left:
            if image:
                st.image(to_pil(image), caption=inspection["filename"], width="stretch")
        with right:
            st.caption(f"Inspection #{inspection['id']} · {inspection['filename']}")
            st.metric("Predicted category", category_label(inspection["predicted_category"]))
            conf = inspection["confidence"]
            if conf is not None:
                st.progress(conf, text=f"Confidence: {conf:.0%}")
            else:
                st.caption("Confidence: not available")
            if inspection["status"] == "failed":
                st.error(f"Inspection failed: {inspection['error']}", icon="❌")
            elif inspection["needs_review"]:
                st.warning("Needs human review before this result is used.", icon="⚠️")
            else:
                st.success("No review needed.", icon="✅")
            if inspection.get("reasoning"):
                with st.expander("Agent reasoning"):
                    st.write(inspection["reasoning"])
            st.caption(f"Model: {inspection['model']} · experimental result")


def distribution_chart(distribution: dict) -> None:
    counts = [distribution[c]["count"] for c in CATEGORIES]
    percents = [distribution[c]["percent"] for c in CATEGORIES]
    labels = [f"{c}\n{CATEGORY_NAMES[c]}" for c in CATEGORIES]

    fig, ax = plt.subplots(figsize=(5.2, 2.8), dpi=200)
    fig.set_facecolor(CHART_SURFACE)
    ax.set_facecolor(CHART_SURFACE)
    bars = ax.bar(labels, counts, color=CHART_SERIES, width=0.55, zorder=2)
    ax.bar_label(
        bars,
        labels=[f"{n}  ({p:g}%)" if n else "0" for n, p in zip(counts, percents)],
        padding=3, fontsize=9, color=CHART_TEXT,
    )
    ax.set_ylabel("Images", fontsize=9, color=CHART_TEXT_MUTED)
    ax.set_ylim(0, max(max(counts) * 1.25, 1))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.grid(True, color=CHART_GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(axis="both", length=0, labelsize=9, colors=CHART_TEXT_MUTED)
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def inspections_table(inspections: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ID": i["id"],
                "File": i["filename"],
                "Predicted": category_label(i["predicted_category"]),
                "Confidence": i["confidence"],
                "Human decision": category_label(i["final_category"]) if i["final_category"] else "–",
                "Status": STATUS_LABELS.get(i["status"], i["status"]),
            }
            for i in inspections
        ]
    )


INSPECTION_COLUMNS = {
    "ID": st.column_config.NumberColumn(width="small"),
    "Confidence": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
}


# --------------------------------------------------------- page: upload

def upload_page() -> None:
    st.title("Upload & Inspect")
    st.write(
        "Upload seed X-ray images. **One image** is inspected straight away; "
        "**several images** are inspected as a batch, with statistics and a report."
    )

    files = st.file_uploader(
        "Seed X-ray images",
        type=ACCEPTED_TYPES,
        accept_multiple_files=True,
        help="PNG, JPG, TIFF or BMP, up to 10 MB each.",
    )

    if files:
        st.caption(f"{len(files)} image(s) selected")
        preview = files[:12]
        cols = st.columns(6)
        for idx, f in enumerate(preview):
            with cols[idx % 6]:
                try:
                    st.image(to_pil(f.getvalue()), caption=f.name, width="stretch")
                except Exception:
                    st.caption(f"⚠️ {f.name}: can't preview")
        if len(files) > len(preview):
            st.caption(f"…and {len(files) - len(preview)} more")

        if len(files) == 1:
            run = st.button("🔍 Inspect image", type="primary")
            batch_name = None
        else:
            batch_name = st.text_input(
                "Batch name", value=f"Batch {datetime.now():%d %b %H:%M}", max_chars=80
            )
            run = st.button(f"🔍 Start batch inspection ({len(files)} images)", type="primary")

        if run:
            _run_inspection(files, batch_name)

    # Results stay on screen after reruns
    if st.session_state.last_single:
        st.subheader("Result")
        inspection, image = st.session_state.last_single
        result_card(inspection, image)

    if st.session_state.last_batch_id:
        batch_id = st.session_state.last_batch_id
        st.success(f"Batch #{batch_id} finished.", icon="✅")
        if st.button("📊 View batch results", type="primary"):
            st.session_state.selected_batch_id = batch_id
            st.switch_page(batch_pg)


def _run_inspection(files, batch_name: str | None) -> None:
    st.session_state.last_single = None
    st.session_state.last_batch_id = None
    by_name = {f.name: f.getvalue() for f in files}

    try:
        with st.spinner("Uploading images…"):
            uploaded = api.upload([(f.name, f.getvalue(), f.type) for f in files])
    except ApiError as exc:
        st.error(str(exc))
        return

    for r in uploaded["rejected"]:
        st.warning(f"**{r['filename']}** was not uploaded: {r['reason']}")
    images = uploaded["images"]
    if not images:
        st.error("None of the files could be uploaded.")
        return

    if len(files) == 1:
        try:
            with st.spinner("Inspecting… (AI agents can take a few seconds)"):
                inspection = api.inspect(images[0]["id"])
        except ApiError as exc:
            st.error(f"Inspection failed: {exc}")
            return
        st.session_state.last_single = (inspection, by_name.get(images[0]["filename"]))
        return

    try:
        batch = api.start_batch([img["id"] for img in images], batch_name)
    except ApiError as exc:
        st.error(f"Could not start the batch: {exc}")
        return

    bar = st.progress(0.0, text=f"Batch #{batch['id']}: starting…")
    deadline = time.monotonic() + BATCH_POLL_LIMIT_SECONDS
    while True:
        try:
            batch = api.get_batch(batch["id"])
        except ApiError as exc:
            st.error(f"Lost contact with the batch: {exc}")
            return
        done, total = batch["processed_images"], batch["total_images"]
        bar.progress(done / total if total else 1.0,
                     text=f"Batch #{batch['id']}: inspected {done} of {total} images")
        if batch["status"] != "processing":
            break
        if time.monotonic() > deadline:
            st.info("The batch is still running. Open **Batch Results** later to see it.")
            st.session_state.selected_batch_id = batch["id"]
            return
        time.sleep(BATCH_POLL_SECONDS)

    st.session_state.last_batch_id = batch["id"]
    st.session_state.selected_batch_id = batch["id"]


# ---------------------------------------------------- page: batch results

def batch_page() -> None:
    st.title("Batch Results")
    try:
        batches = api.list_batches()
    except ApiError as exc:
        st.error(str(exc))
        return
    if not batches:
        st.info("No batches yet. Upload several images on **Upload & Inspect** to start one.")
        return

    ids = [b["id"] for b in batches]
    names = {b["id"]: b for b in batches}
    selected = st.session_state.selected_batch_id
    batch_id = st.selectbox(
        "Batch",
        ids,
        index=ids.index(selected) if selected in ids else 0,
        format_func=lambda i: (
            f"#{i} · {names[i]['name'] or 'Unnamed'} · {names[i]['total_images']} images · "
            f"{names[i]['status']} · {fmt_time(names[i]['created_at'])}"
        ),
    )
    if batch_id is None:
        st.error("Select a batch to view its results.")
        return
    st.session_state.selected_batch_id = batch_id

    try:
        batch = api.get_batch(batch_id)
    except ApiError as exc:
        st.error(str(exc))
        return

    if batch["status"] == "processing":
        _live_progress(batch_id)
        return
    if batch["status"] == "interrupted":
        st.warning(
            "This batch was interrupted (the backend restarted while it was running). "
            "Only the images listed below were inspected."
        )

    summary = batch["summary"]
    inspections = batch["inspections"]

    # Key numbers
    c = st.columns(5)
    c[0].metric("Images inspected", f"{summary['processed']} / {summary['total_images']}")
    c[1].metric("Need review", summary["pending_review"])
    c[2].metric("Reviewed by a human", summary["reviewed"])
    c[3].metric("Failed", summary["failed"])
    avg = summary["average_confidence"]
    c[4].metric("Average confidence", f"{avg:.0%}" if avg is not None else "–")

    # Damage distribution: chart + the same numbers as a table
    st.subheader("Damage distribution")
    dist = summary["distribution"]
    if sum(d["count"] for d in dist.values()) == 0:
        st.info(
            "No image in this batch has a damage category yet. Unclassified images "
            "count here once a human reviewer assigns a category."
        )
    else:
        chart_col, table_col = st.columns([3, 2], gap="large")
        with chart_col:
            distribution_chart(dist)
        with table_col:
            st.dataframe(
                pd.DataFrame(
                    [{"Category": category_label(code), "Images": dist[code]["count"],
                      "Percent": f"{dist[code]['percent']:g}%"} for code in CATEGORIES]
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption("Reviewed images count under the human reviewer's category.")

    # Cases for human review
    open_cases = [i for i in inspections if i["status"] in ("pending_review", "failed")]
    st.subheader(f"Cases needing human review ({len(open_cases)})")
    if open_cases:
        st.dataframe(inspections_table(open_cases), hide_index=True,
                     width="stretch", column_config=INSPECTION_COLUMNS)
        for inspection in open_cases:
            _review_controls(inspection)
    else:
        st.success("No open cases: every uncertain result has been reviewed.", icon="✅")

    # All results
    st.subheader("All results")
    st.dataframe(inspections_table(inspections), hide_index=True,
                 width="stretch", column_config=INSPECTION_COLUMNS)

    with st.expander(f"Images ({len(inspections)})"):
        cols = st.columns(6)
        for idx, ins in enumerate(inspections):
            with cols[idx % 6]:
                try:
                    st.image(thumbnail(ins["image_id"]), width="stretch")
                except (ApiError, OSError):
                    st.caption("Image unavailable")
                flag = " ⚠️" if ins["status"] in ("pending_review", "failed") else ""
                conf = f" · {ins['confidence']:.0%}" if ins["confidence"] is not None else ""
                code = ins["final_category"] or ins["predicted_category"] or "Unclassified"
                st.caption(f"#{ins['id']} {ins['filename']}  \n**{code}**{conf}{flag}")

    _report_section(batch_id)


def _review_controls(inspection: dict) -> None:
    with st.expander(f"Review inspection #{inspection['id']} · {inspection['filename']}"):
        if inspection["error"]:
            st.error(f"Inspection failed: {inspection['error']}")
        elif inspection["reasoning"]:
            st.caption(inspection["reasoning"])

        can_approve = (
            inspection["status"] == "pending_review"
            and inspection["predicted_category"] is not None
        )
        if can_approve:
            choice = st.radio(
                "Decision",
                ["Approve prediction", "Override category"],
                horizontal=True,
                key=f"review_decision_{inspection['id']}",
            )
            decision = "approve" if choice == "Approve prediction" else "override"
        else:
            st.caption("This inspection has no prediction to approve; assign a category.")
            decision = "override"

        final_category = None
        if decision == "override":
            predicted = inspection["predicted_category"]
            final_category = st.selectbox(
                "Final category",
                CATEGORIES,
                index=CATEGORIES.index(predicted) if predicted in CATEGORIES else 0,
                format_func=category_label,
                key=f"review_category_{inspection['id']}",
            )

        with st.form(key=f"review_form_{inspection['id']}"):
            reviewer = st.text_input("Reviewer", value="inspector")
            comment = st.text_area("Comment (optional)")
            submitted = st.form_submit_button("Save human review", type="primary")

        if submitted:
            if not reviewer.strip():
                st.error("Enter a reviewer name before saving the review.")
                return
            try:
                api.review(
                    inspection["id"],
                    reviewer.strip(),
                    decision,
                    final_category,
                    comment.strip() or None,
                )
            except ApiError as exc:
                st.error(f"Could not save review: {exc}")
            else:
                st.success("Review saved.")
                st.rerun()


@st.fragment(run_every=BATCH_POLL_SECONDS)
def _live_progress(batch_id: int) -> None:
    try:
        batch = api.get_batch(batch_id)
    except ApiError as exc:
        st.error(str(exc))
        return
    done, total = batch["processed_images"], batch["total_images"]
    st.progress(done / total if total else 0.0,
                text=f"Inspecting… {done} of {total} images done")
    st.caption("This page updates by itself.")
    if batch["status"] != "processing":
        st.rerun()


def _demote_headings(markdown: str, levels: int = 2) -> str:
    """Show the report's headings two levels smaller, so they sit under the page title."""
    return re.sub(r"^(#{1,4}) ", lambda m: "#" * min(len(m.group(1)) + levels, 6) + " ",
                  markdown, flags=re.MULTILINE)


def _report_section(batch_id: int) -> None:
    st.subheader("Inspection report")
    try:
        report = api.get_report(batch_id)
    except ApiError as exc:
        st.error(str(exc))
        return

    label = "🔄 Regenerate report" if report else "📝 Generate report"
    if st.button(label, help="Run again after human reviews to include their decisions."):
        try:
            with st.spinner("The report agent is writing the report…"):
                api.create_report(batch_id)
        except ApiError as exc:
            st.error(f"Report generation failed: {exc}")
        else:
            st.rerun()  # redraw with the new report and the "Regenerate" label

    if not report:
        st.caption("No report yet for this batch.")
        return

    content = report["content"]
    st.caption(
        f"Generated {fmt_time(report['created_at'])} by {content['generated_by']} · "
        "experimental: check uncertain cases before relying on it"
    )
    with st.container(border=True):
        st.markdown(_demote_headings(content["report_markdown"]))
    st.download_button(
        "⬇️ Download report (.md)",
        data=content["report_markdown"],
        file_name=f"seedsense_batch_{batch_id}_report.md",
        mime="text/markdown",
    )


# ------------------------------------------------------------- navigation

upload_pg = st.Page(upload_page, title="Upload & Inspect", icon="📤", default=True)
batch_pg = st.Page(batch_page, title="Batch Results", icon="📊")

nav = st.navigation([upload_pg, batch_pg])
sidebar_status()
nav.run()
