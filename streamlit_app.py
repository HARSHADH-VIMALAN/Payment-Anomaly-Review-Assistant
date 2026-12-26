from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st


# =============================================================================
# PAYGUARD | PAYMENT ANOMALY REVIEW ASSISTANT
# Keep this file in the project root beside SRC/ and Output/.
# All inference, fallback, policy and ranking logic is delegated to SRC.
# =============================================================================

st.set_page_config(
    page_title="PayGuard | Payment Review",
    page_icon="P",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_NAME = "PAYGUARD"
REQUIRED_FIELDS = ["event_id", "account_id", "event_time", "amount"]
OPTIONAL_FIELDS = ["chronological_block", "evaluation_block"]
MIN_QUEUE_SIZE = 10


# -----------------------------------------------------------------------------
# PROJECT PATHS AND EXISTING REUSABLE MODULES
# -----------------------------------------------------------------------------

def find_project_root() -> Path | None:
    starts = []
    try:
        starts.append(Path(__file__).resolve().parent)
    except NameError:
        pass
    starts.append(Path.cwd().resolve())

    checked = set()
    for start in starts:
        for folder in (start, *start.parents):
            folder = folder.resolve()
            if folder in checked:
                continue
            checked.add(folder)
            if (folder / "SRC").is_dir() and (folder / "Output").is_dir():
                return folder
    return None


PROJECT_ROOT = find_project_root()
PROJECT_ERROR = None
inference_pipeline = None
failure_handling = None
policy_queue = None

if PROJECT_ROOT is not None:
    os.chdir(PROJECT_ROOT)
    SRC_DIR = PROJECT_ROOT / "SRC"
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    try:
        import payment_inference_pipeline as inference_pipeline
        import day14_failure_handling as failure_handling
        import day18_policy_queue as policy_queue
    except Exception as exc:
        PROJECT_ERROR = f"Could not import the supplied SRC modules: {exc}"
else:
    PROJECT_ERROR = (
        "Project root not found. Place streamlit_app.py in the folder that "
        "contains both the SRC and Output folders."
    )


# -----------------------------------------------------------------------------
# VISUAL SYSTEM
# -----------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --pg-ink: #172536;
        --pg-muted: #6d7886;
        --pg-line: #e3e8ed;
        --pg-blue: #123b70;
        --pg-blue-dark: #0d315f;
        --pg-teal: #d9f2eb;
        --pg-teal-ink: #126a5a;
        --pg-page: #f4f7f8;
        --pg-panel: #ffffff;
        --pg-soft: #eef3f7;
        --pg-red: #f9e4e4;
        --pg-red-ink: #a83b43;
        --pg-amber: #fff0d8;
        --pg-amber-ink: #8b5c12;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--pg-ink);
    }
    .stApp { background: var(--pg-page); }
    [data-testid="stHeader"] {
        height: 3.65rem;
        background: rgba(244,247,248,.98);
        border-bottom: 1px solid #e8edf0;
        z-index: 1000;
    }
    [data-testid="stToolbar"] { right: 1.15rem; }
    #MainMenu, footer { visibility: hidden; }
    .block-container {
        max-width: 1480px;
        padding-top: 4.25rem !important;
        padding-bottom: 3rem !important;
    }
    .pg-top-clearance { height: .25rem; }

    /* Main application navigation */
    div[data-testid="stHorizontalBlock"]:has(.pg-brand) {
        align-items: center;
        background: #fff;
        border: 1px solid #e4e9ed;
        border-radius: 12px;
        padding: 7px 18px;
        min-height: 66px;
        box-shadow: 0 3px 12px rgba(22,42,60,.035);
        margin-bottom: 24px;
    }
    .pg-brand {
        display:flex; align-items:center; gap:11px; min-height:48px;
    }
    .pg-brand-mark {
        width:38px; height:38px; border-radius:50%;
        background:#123b70; color:#fff; display:flex;
        align-items:center; justify-content:center;
        font:800 18px 'Manrope',sans-serif;
        box-shadow:0 0 0 4px #edf2f7;
    }
    .pg-brand-name {
        font:800 17px 'Manrope',sans-serif;
        letter-spacing:-.45px; color:#172536; line-height:1.15;
    }
    .pg-brand-sub {
        color:#788390; font-size:9px; letter-spacing:1.15px;
        text-transform:uppercase; margin-top:4px;
    }
    div[data-testid="stRadio"] > label { display:none; }
    div[data-testid="stRadio"] div[role="radiogroup"] {
        display:flex; justify-content:flex-end; align-items:center;
        gap:4px; flex-wrap:wrap;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label {
        background:transparent; border:1px solid transparent;
        border-radius:8px; padding:8px 11px !important;
        min-height:35px;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
        display:none !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label p {
        color:#465361; font-size:12px; font-weight:600;
        white-space:nowrap; margin:0;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label[data-checked="true"] {
        background:#edf3f8; border-color:#dce6ef;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label[data-checked="true"] p {
        color:var(--pg-blue);
    }

    /* Case header and section hierarchy */
    .pg-case-head {
        display:flex; justify-content:space-between; align-items:flex-start;
        gap:20px; padding:0 2px 17px; border-bottom:1px solid var(--pg-line);
        margin-bottom:18px;
    }
    .pg-kicker {
        color:#244e78; font:800 11px 'Manrope',sans-serif;
        letter-spacing:1.05px; text-transform:uppercase; margin-bottom:7px;
    }
    .pg-case-title {
        color:#172536; font:800 clamp(24px,3vw,34px) 'Manrope',sans-serif;
        letter-spacing:-1.1px; line-height:1.18;
    }
    .pg-case-copy {
        color:#74808d; font-size:13px; line-height:1.65;
        margin-top:8px; max-width:900px;
    }
    .pg-case-meta {
        white-space:nowrap; text-align:right; color:#315779;
        font-size:11px; font-weight:700; padding-top:22px;
    }
    .pg-section-title {
        font:800 20px 'Manrope',sans-serif; letter-spacing:-.4px;
        color:#1b2a3b; margin:19px 0 4px;
    }
    .pg-section-copy { color:#77828f; font-size:12px; margin-bottom:14px; }
    .pg-panel {
        background:#fff; border:1px solid #e3e8ed; border-radius:12px;
        padding:17px 19px; margin:12px 0;
    }
    .pg-panel-title { font:700 15px 'Manrope',sans-serif; color:#203247; }
    .pg-panel-copy { color:#77828f; font-size:12px; line-height:1.6; margin-top:5px; }
    .pg-chip {
        display:inline-block; padding:5px 9px; border-radius:5px;
        font-size:10px; font-weight:700; letter-spacing:.15px;
        margin-right:5px; border:1px solid transparent;
    }
    .pg-chip-blue { background:#e8eff8; color:#234e7b; border-color:#d8e3ef; }
    .pg-chip-green { background:#dff3ec; color:#176957; border-color:#cce9df; }
    .pg-chip-amber { background:#fff1db; color:#8b5c12; border-color:#f4e2c2; }
    .pg-chip-red { background:#fae7e7; color:#a13e45; border-color:#f0d4d5; }
    .pg-note {
        background:#f0f4f7; border:1px solid #e1e8ed; border-radius:8px;
        color:#657282; padding:11px 13px; font-size:11px; line-height:1.55;
        margin:10px 0 15px;
    }
    .pg-step {
        background:#fff; border:1px solid #e4e9ed; border-radius:10px;
        padding:13px 15px; margin:8px 0;
    }
    .pg-step-no {
        color:#123b70; background:#edf3f8; border-radius:7px;
        width:34px; height:34px; display:flex; align-items:center;
        justify-content:center; font:800 12px 'Manrope',sans-serif;
        flex:0 0 34px;
    }
    .pg-step-title { font-weight:700; font-size:13px; color:#203247; }
    .pg-step-copy { font-size:11px; color:#74808d; line-height:1.55; margin-top:3px; }
    .pg-footer {
        border-top:1px solid var(--pg-line); margin-top:34px; padding-top:13px;
        color:#87919c; font-size:10px; letter-spacing:.25px;
        display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap;
    }

    /* Streamlit controls */
    .stButton > button, .stDownloadButton > button {
        border-radius:7px; min-height:37px; font-size:12px;
        font-weight:700; border:1px solid #dbe3ea;
    }
    .stButton > button[kind="primary"] {
        background:#123b70; border-color:#123b70; color:#fff;
    }
    .stButton > button[kind="primary"]:hover {
        background:#0d315f; border-color:#0d315f; color:#fff;
    }
    div[data-testid="stMetric"] {
        background:#fff; border:1px solid #e4e9ed; border-radius:10px;
        padding:13px 15px; box-shadow:0 2px 8px rgba(25,45,65,.025);
    }
    div[data-testid="stMetricLabel"] p { color:#687584; font-size:11px; }
    div[data-testid="stMetricValue"] { color:#1c2a3a; font-family:'Manrope',sans-serif; }
    div[data-testid="stTabs"] button {
        font-size:12px; font-weight:600; color:#5b6877;
    }
    div[data-testid="stDataFrame"], div[data-testid="stDataEditor"] {
        border:1px solid #e3e8ed; border-radius:9px; overflow:hidden;
    }
    .stTextInput input, .stSelectbox div[data-baseweb="select"],
    .stDateInput input, .stNumberInput input {
        border-radius:7px;
    }
    @media (max-width: 800px) {
        .block-container { padding-left:1rem !important; padding-right:1rem !important; }
        .pg-case-head { display:block; }
        .pg-case-meta { text-align:left; padding-top:12px; white-space:normal; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# DATA AND INFERENCE HELPERS
# -----------------------------------------------------------------------------

def required_project_files() -> list[str]:
    return [
        "Output/ledger.csv",
        "Output/past_features.csv",
        "Output/policy_cards.csv",
        "Output/selected_component_settings.json",
        "Output/queue_baseline_model.npz",
        "Output/neural_priority_model.npz",
        "SRC/payment_inference_pipeline.py",
        "SRC/day14_failure_handling.py",
        "SRC/day18_policy_queue.py",
    ]


def missing_project_files() -> list[str]:
    if PROJECT_ROOT is None:
        return required_project_files()
    return [name for name in required_project_files()
            if not (PROJECT_ROOT / name).is_file()]


def load_resources():
    if PROJECT_ROOT is None or inference_pipeline is None or failure_handling is None:
        raise RuntimeError(PROJECT_ERROR or "Project modules are unavailable.")
    os.chdir(PROJECT_ROOT)
    resources = inference_pipeline.load_resources()
    evidence_lookup = failure_handling.load_evidence_lookup()
    return resources, evidence_lookup


def prepare_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        raise ValueError("The uploaded CSV contains no payment records.")

    missing = [name for name in REQUIRED_FIELDS if name not in frame.columns]
    if missing:
        raise ValueError("Required columns are missing: " + ", ".join(missing))

    data = frame.copy()
    data["event_id"] = data["event_id"].fillna("").astype(str).str.strip()
    data["account_id"] = data["account_id"].fillna("").astype(str).str.strip()

    if data["event_id"].eq("").any():
        raise ValueError("event_id cannot be blank.")
    if data["account_id"].eq("").any():
        raise ValueError("account_id cannot be blank.")
    if data["event_id"].duplicated().any():
        raise ValueError("The CSV contains duplicate event_id values.")

    parsed_time = pd.to_datetime(data["event_time"], errors="coerce")
    if parsed_time.isna().any():
        raise ValueError("One or more event_time values are invalid.")
    data["event_time"] = parsed_time

    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    if data["amount"].isna().any() or (data["amount"] <= 0).any():
        raise ValueError("amount must contain positive numeric values.")

    if "chronological_block" not in data.columns:
        data["chronological_block"] = "UPLOAD-1"
    else:
        data["chronological_block"] = (
            data["chronological_block"].fillna("UPLOAD-1").astype(str).str.strip()
        )
        data.loc[data["chronological_block"].eq(""), "chronological_block"] = "UPLOAD-1"

    if "evaluation_block" not in data.columns:
        data["evaluation_block"] = "LIVE"
    else:
        data["evaluation_block"] = (
            data["evaluation_block"].fillna("LIVE").astype(str).str.strip()
        )
        data.loc[data["evaluation_block"].eq(""), "evaluation_block"] = "LIVE"

    # Explicit input contract: labels, reasons and other extra columns are ignored.
    return data[REQUIRED_FIELDS + OPTIONAL_FIELDS].copy()


def run_assessment(frame: pd.DataFrame, resources, evidence_lookup) -> pd.DataFrame:
    candidates = prepare_candidates(frame)
    results = []

    for record in candidates.to_dict(orient="records"):
        result = failure_handling.infer_with_fallback(
            record, resources, evidence_lookup
        )
        if not isinstance(result, dict):
            raise TypeError("The SRC fallback module returned an unexpected result.")
        result = dict(result)

        # Preserve the candidate's identifiers and queue grouping metadata.
        for field in REQUIRED_FIELDS + OPTIONAL_FIELDS:
            result.setdefault(field, record.get(field))
        results.append(result)

    assessed = pd.DataFrame(results)
    if assessed.empty:
        return assessed

    # Day 18 remains the authority for eligibility and ranked queue selection.
    return policy_queue.rank_eligible_queues(
        assessed, min_queue_size=MIN_QUEUE_SIZE
    )


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.fillna(False).astype(str).str.strip().str.lower().isin(
        ["true", "1", "yes", "y"]
    )


def assessment_summary(frame: pd.DataFrame) -> dict:
    if frame is None or frame.empty:
        return {"total": 0, "scored": 0, "eligible": 0, "held": 0, "selected": 0}

    status = frame.get("status", pd.Series("", index=frame.index)).astype(str)
    eligible = as_bool(frame.get("policy_eligible", pd.Series(False, index=frame.index)))
    selected = as_bool(frame.get("policy_selected_for_review", pd.Series(False, index=frame.index)))
    return {
        "total": int(len(frame)),
        "scored": int(status.eq("ok").sum()),
        "eligible": int(eligible.sum()),
        "held": int((~eligible).sum()),
        "selected": int(selected.sum()),
    }


def selected_queue(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty or "policy_selected_for_review" not in frame.columns:
        return pd.DataFrame()
    return frame.loc[as_bool(frame["policy_selected_for_review"])].copy()


def serialise_csv(frame: pd.DataFrame) -> bytes:
    output = frame.copy()
    for col in output.columns:
        if output[col].map(lambda value: isinstance(value, (list, tuple, dict))).any():
            output[col] = output[col].map(
                lambda value: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (list, tuple, dict)) else value
            )
    return output.to_csv(index=False).encode("utf-8-sig")


def save_assessment(frame: pd.DataFrame) -> str:
    if PROJECT_ROOT is None:
        return "Not saved: project root is unavailable."
    output_dir = PROJECT_ROOT / "todays output"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"payment_assessment_{stamp}.csv"
    path.write_bytes(serialise_csv(frame))
    return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")


def display_payment_table(frame: pd.DataFrame, height: int = 390):
    preferred = [
        "event_id", "account_id", "status", "policy_id", "policy_status",
        "event_time", "amount", "component_score", "policy_eligible",
        "policy_review_queue_position", "policy_ranking_status",
    ]
    columns = [col for col in preferred if col in frame.columns]
    if not columns:
        columns = list(frame.columns)
    st.dataframe(
        frame[columns], use_container_width=True, hide_index=True, height=height
    )


def section_title(title: str, copy: str = ""):
    st.markdown(
        f'<div class="pg-section-title">{title}</div>'
        f'<div class="pg-section-copy">{copy}</div>',
        unsafe_allow_html=True,
    )


def payment_evidence(frame: pd.DataFrame, key: str):
    if frame is None or frame.empty or "event_id" not in frame.columns:
        st.info("No payment assessment is available yet.")
        return

    options = frame["event_id"].astype(str).tolist()
    chosen = st.selectbox("Select payment", options, key=key)
    record = frame.loc[frame["event_id"].astype(str).eq(chosen)].iloc[0]

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("**Payment and account context**")
        for field in [
            "event_id", "account_id", "event_time", "amount",
            "prior_account_event_count", "prior_event_count_10m",
            "prior_median_amount", "amount_to_prior_median_ratio",
            "neighbor_count", "prior_event_ids", "neighbor_evidence_ids",
        ]:
            if field in record.index:
                st.write(field.replace("_", " ").title(), record[field])
    with right:
        st.markdown("**Policy and source trace**")
        for field in [
            "status", "model_scoring", "policy_id", "policy_status",
            "policy_eligible", "policy_eligibility_reason",
            "policy_evidence_id", "policy_source_pointer", "source_pointer",
        ]:
            if field in record.index:
                st.write(field.replace("_", " ").title(), record[field])

    with st.expander("Fallback details"):
        for field in [
            "fallback_action", "fallback_reason", "missing_evidence_event_ids",
            "policy_text", "policy_ranking_status",
        ]:
            if field in record.index:
                st.write(field.replace("_", " ").title(), record[field])


# -----------------------------------------------------------------------------
# SESSION STATE AND RUNTIME RESOURCES
# -----------------------------------------------------------------------------

for key, default in [
    ("assessment", None),
    ("assessment_filename", ""),
    ("assessment_saved_path", ""),
    ("manual_result", None),
    ("review_status", {}),
    ("dismissed_queue_ids", []),
    ("selected_payment_ids", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default

missing_files = missing_project_files()
runtime_resources = None
evidence_lookup = None
resource_error = PROJECT_ERROR

if not missing_files and resource_error is None:
    try:
        runtime_resources, evidence_lookup = load_resources()
    except Exception as exc:
        resource_error = str(exc)


# -----------------------------------------------------------------------------
# TOP NAVIGATION — BRAND AND WORKSPACE LINKS ON ONE ROW
# -----------------------------------------------------------------------------

brand_col, nav_col = st.columns([1.05, 2.4], vertical_alignment="center")
with brand_col:
    st.markdown(
        """
        <div class="pg-brand">
          <div class="pg-brand-mark">P</div>
          <div>
            <div class="pg-brand-name">PAYGUARD</div>
            <div class="pg-brand-sub">Payment anomaly review assistant</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with nav_col:
    page = st.radio(
        "Workspace",
        ["Work Queue", "Payments", "Evidence", "Pipeline"],
        horizontal=True,
        label_visibility="collapsed",
        key="pg_main_navigation",
    )

st.markdown(
    """
    <div class="pg-case-head">
      <div>
        <div class="pg-kicker">Payment operations / Review workspace</div>
        <div class="pg-case-title">Payment activity review</div>
        <div class="pg-case-copy">
          Review incoming payment candidates against account history, supporting
          evidence and the project's policy controls. Selected records are presented
          for human review; the application does not automatically block payments.
        </div>
      </div>
      <div class="pg-case-meta">POLICY-AWARE&nbsp;&nbsp; · &nbsp;&nbsp;EVIDENCE-LED<br>
      <span style="color:#788593;font-weight:500;">Human decision required</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if missing_files or resource_error:
    with st.container(border=True):
        st.error("PayGuard cannot start the assessment workflow because project resources are unavailable.")
        if missing_files:
            st.write("Required project files not found:")
            st.code("\n".join(missing_files), language="text")
        if resource_error:
            st.write(str(resource_error))
        st.caption(
            "Keep streamlit_app.py in the project root, with the supplied SRC folder "
            "and the required historical data, policy and model files inside Output."
        )
    st.stop()


# -----------------------------------------------------------------------------
# SHARED ASSESSMENT STATE
# -----------------------------------------------------------------------------

assessment = st.session_state.assessment
summary = assessment_summary(assessment) if assessment is not None else None
queue = selected_queue(assessment) if assessment is not None else pd.DataFrame()

if not queue.empty and st.session_state.dismissed_queue_ids:
    queue = queue.loc[
        ~queue["event_id"].astype(str).isin(st.session_state.dismissed_queue_ids)
    ].copy()


# =============================================================================
# WORK QUEUE
# =============================================================================

if page == "Work Queue":
    section_title(
        "Work queue",
        "A live view of the latest payment assessment and the items requiring reviewer attention.",
    )

    if assessment is None:
        ledger, past, past_lookup, policy_lookup, weight, baseline, neural = runtime_resources
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Historical payments", f"{len(ledger):,}")
        m2.metric("Feature records", f"{len(past):,}")
        m3.metric("Policy definitions", f"{len(policy_lookup):,}")
        m4.metric("Model component weight", f"{weight:g}")

        st.markdown(
            """
            <div class="pg-panel">
              <div class="pg-panel-title">Assessment workspace</div>
              <div class="pg-panel-copy">
                No candidate batch has been assessed in this session. Open Payments to
                upload a candidate CSV or enter a single payment for assessment.
                The historical ledger and saved inference resources are loaded and ready.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info("Start by opening Payments and submitting a candidate payment file.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Payments assessed", f"{summary['total']:,}")
        c2.metric("Model scored", f"{summary['scored']:,}")
        c3.metric("Policy eligible", f"{summary['eligible']:,}")
        c4.metric("Held / excluded", f"{summary['held']:,}")
        c5.metric("Selected for review", f"{summary['selected']:,}")

        st.markdown(
            '<div class="pg-panel-title" style="margin:19px 0 8px;">Current review items</div>',
            unsafe_allow_html=True,
        )
        if queue.empty:
            st.info("No payments are currently selected for the ranked review queue.")
            if summary["eligible"] > 0:
                st.caption(
                    f"{summary['eligible']} payment(s) passed the policy gate, but no "
                    f"chronological block reached the minimum of {MIN_QUEUE_SIZE} eligible records."
                )
            else:
                st.caption(
                    "No records passed the current policy eligibility conditions. "
                    "Open Evidence to inspect the fallback and policy outcomes."
                )
        else:
            display_payment_table(queue.head(10), height=365)
            st.download_button(
                "Export current queue",
                serialise_csv(queue),
                file_name="payguard_review_queue.csv",
                mime="text/csv",
            )

        section_title("Assessment source", "Latest candidate batch processed by the existing inference pipeline.")
        st.write(st.session_state.assessment_filename or "Manual assessment")
        st.caption(f"Saved result: {st.session_state.assessment_saved_path}")


# =============================================================================
# PAYMENTS — CASE MANAGEMENT-STYLE PAYMENT REVIEW
# =============================================================================

elif page == "Payments":
    section_title(
        "Payments",
        "Search, assess and manage payment records. The review list contains only records selected by the Day 18 policy queue.",
    )

    with st.expander("Submit a payment batch", expanded=assessment is None):
        template = pd.DataFrame([{
            "event_id": "PAY-NEW-001",
            "account_id": "ACC-014",
            "event_time": "2026-12-20 10:30:00",
            "amount": 1250.00,
            "chronological_block": "UPLOAD-1",
            "evaluation_block": "LIVE",
        }])
        left, right = st.columns([3, 1])
        with left:
            st.write("Upload a CSV with event_id, account_id, event_time and amount.")
            st.caption("chronological_block and evaluation_block are optional. Extra columns are ignored.")
        with right:
            st.download_button(
                "Download input template",
                template.to_csv(index=False).encode("utf-8-sig"),
                file_name="payguard_candidate_template.csv",
                mime="text/csv",
                use_container_width=True,
            )

        uploaded = st.file_uploader("Candidate payment CSV", type=["csv"], key="pg_payment_upload")
        if uploaded is not None:
            try:
                incoming = pd.read_csv(uploaded, low_memory=False)
                st.caption(f"{uploaded.name}  ·  {len(incoming):,} rows  ·  {len(incoming.columns)} columns")
                st.dataframe(incoming.head(8), use_container_width=True, hide_index=True)
                if st.button("Run payment assessment", type="primary", key="pg_run_assessment"):
                    with st.spinner("Checking account history, evidence, model scores and policy eligibility..."):
                        result = run_assessment(incoming, runtime_resources, evidence_lookup)
                    st.session_state.assessment = result
                    st.session_state.assessment_filename = uploaded.name
                    st.session_state.assessment_saved_path = save_assessment(result)
                    st.session_state.dismissed_queue_ids = []
                    st.session_state.review_status = {}
                    st.success("Assessment completed. Results are shown below.")
                    st.rerun()
            except Exception as exc:
                st.error(f"The CSV could not be assessed: {exc}")

    # Single-record assessment is available without bypassing the pipeline.
    with st.expander("Assess one payment manually", expanded=False):
        with st.form("pg_manual_payment_form"):
            f1, f2 = st.columns(2)
            event_id = f1.text_input("Payment ID", placeholder="PAY-NEW-101")
            account_id = f2.text_input("Account ID", placeholder="ACC-014")
            f3, f4 = st.columns(2)
            event_time = f3.text_input("Payment date and time", value=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            amount = f4.number_input("Amount", min_value=0.01, value=1250.00, step=100.0)
            submitted = st.form_submit_button("Assess payment", type="primary", use_container_width=True)
        if submitted:
            try:
                single = pd.DataFrame([{
                    "event_id": event_id,
                    "account_id": account_id,
                    "event_time": event_time,
                    "amount": amount,
                    "chronological_block": "MANUAL-1",
                    "evaluation_block": "LIVE",
                }])
                result = run_assessment(single, runtime_resources, evidence_lookup)
                st.session_state.assessment = result
                st.session_state.assessment_filename = "Manual candidate"
                st.session_state.assessment_saved_path = save_assessment(result)
                st.session_state.dismissed_queue_ids = []
                st.success("Manual candidate assessed.")
                st.rerun()
            except Exception as exc:
                st.error(f"The candidate could not be assessed: {exc}")

    if assessment is not None:
        summary = assessment_summary(assessment)
        st.markdown(
            f'<div style="margin:18px 0 10px;"><span class="pg-chip pg-chip-blue">LATEST ASSESSMENT</span>'
            f'<span class="pg-chip pg-chip-green">{summary["selected"]} SELECTED FOR REVIEW</span></div>',
            unsafe_allow_html=True,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Incoming payments", f"{summary['total']:,}")
        m2.metric("Model scored", f"{summary['scored']:,}")
        m3.metric("Policy eligible", f"{summary['eligible']:,}")
        m4.metric("Held / excluded", f"{summary['held']:,}")

        tab_alerted, tab_review, tab_search = st.tabs(["Alerted", "For Review", "Payments Search"])

        with tab_alerted:
            held = assessment.loc[
                ~as_bool(assessment.get("policy_eligible", pd.Series(False, index=assessment.index)))
            ].copy()
            if held.empty:
                st.info("There are no held or excluded payments in this assessment.")
            else:
                st.caption("Records held by history, evidence or policy checks. These are not part of the ranked review queue.")
                display_payment_table(held, height=330)

        with tab_review:
            current_queue = selected_queue(assessment)
            if st.session_state.dismissed_queue_ids:
                current_queue = current_queue.loc[
                    ~current_queue["event_id"].astype(str).isin(st.session_state.dismissed_queue_ids)
                ].copy()

            st.markdown(
                '<div class="pg-panel-title" style="margin:6px 0 5px;">Payments for review</div>'
                '<div class="pg-panel-copy">Policy-eligible payments selected by the existing chronological ranking process.</div>',
                unsafe_allow_html=True,
            )
            if current_queue.empty:
                st.info("No payments have been selected for the ranked review queue.")
                st.caption(
                    f"A chronological block must contain at least {MIN_QUEUE_SIZE} eligible candidates. "
                    "The interface does not override this policy rule."
                )
            else:
                # Selection is a reviewer-side UI state; it does not alter model outputs.
                editable = current_queue.copy()
                editable.insert(0, "Select", editable["event_id"].astype(str).isin(
                    st.session_state.selected_payment_ids
                ))
                visible = [
                    col for col in [
                        "Select", "event_id", "account_id", "status", "policy_id",
                        "event_time", "amount", "component_score",
                        "policy_review_queue_position",
                    ] if col in editable.columns
                ]
                edited = st.data_editor(
                    editable[visible],
                    use_container_width=True,
                    hide_index=True,
                    height=360,
                    disabled=[col for col in visible if col != "Select"],
                    column_config={
                        "Select": st.column_config.CheckboxColumn(
                            "Select", help="Select payment records for a reviewer action."
                        ),
                        "event_id": st.column_config.TextColumn("Payment ID"),
                        "account_id": st.column_config.TextColumn("Account"),
                        "amount": st.column_config.NumberColumn("Amount", format="%.2f"),
                        "component_score": st.column_config.NumberColumn("Priority score", format="%.5f"),
                        "policy_review_queue_position": st.column_config.NumberColumn("Queue position", format="%d"),
                    },
                    key="pg_queue_editor",
                )
                chosen_ids = edited.loc[edited["Select"], "event_id"].astype(str).tolist()
                st.session_state.selected_payment_ids = chosen_ids

                st.caption(f"{len(chosen_ids)} payment(s) selected.")
                action_left, action_mid, action_right = st.columns([1.2, 1.3, 1.2])
                with action_left:
                    status_choice = st.selectbox(
                        "Review status",
                        ["In review", "Reviewed", "Escalated"],
                        key="pg_review_status_choice",
                        label_visibility="collapsed",
                    )
                    if st.button("Apply status", use_container_width=True, disabled=not chosen_ids):
                        for payment_id in chosen_ids:
                            st.session_state.review_status[payment_id] = status_choice
                        st.success(f"Updated reviewer status for {len(chosen_ids)} payment(s).")
                        st.rerun()
                with action_mid:
                    if st.button("Remove from review list", use_container_width=True, disabled=not chosen_ids):
                        st.session_state.dismissed_queue_ids = list(set(
                            st.session_state.dismissed_queue_ids + chosen_ids
                        ))
                        st.session_state.selected_payment_ids = []
                        st.rerun()
                with action_right:
                    st.download_button(
                        "Export review list",
                        serialise_csv(current_queue),
                        file_name="payguard_payments_for_review.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

                if chosen_ids:
                    st.markdown("**Selected payment details**")
                    payment_evidence(current_queue, "pg_selected_payment_detail")

                if st.session_state.review_status:
                    status_frame = pd.DataFrame([
                        {"event_id": key, "review_status": value}
                        for key, value in st.session_state.review_status.items()
                    ])
                    with st.expander("Reviewer activity in this session"):
                        st.dataframe(status_frame, use_container_width=True, hide_index=True)

        with tab_search:
            query = st.text_input("Search by payment ID or account ID", key="pg_payment_search")
            filtered = assessment.copy()
            if query.strip():
                q = query.strip().lower()
                mask = (
                    filtered["event_id"].astype(str).str.lower().str.contains(q, na=False)
                    | filtered["account_id"].astype(str).str.lower().str.contains(q, na=False)
                )
                filtered = filtered.loc[mask]
            st.caption(f"{len(filtered):,} matching payment record(s).")
            display_payment_table(filtered, height=390)
            st.download_button(
                "Export search results",
                serialise_csv(filtered),
                file_name="payguard_payment_search.csv",
                mime="text/csv",
            )


# =============================================================================
# EVIDENCE AND CASE TRACE
# =============================================================================

elif page == "Evidence":
    section_title(
        "Evidence and decision trace",
        "Inspect account history, historical neighbours, evidence references, fallback outcomes and policy decisions for an assessed payment.",
    )
    if assessment is None:
        st.info("Run a payment assessment before opening an evidence record.")
    else:
        payment_evidence(assessment, "pg_evidence_payment")
        with st.expander("Complete assessment record"):
            st.dataframe(assessment, use_container_width=True, hide_index=True, height=420)


# =============================================================================
# PIPELINE REFERENCE
# =============================================================================

elif page == "Pipeline":
    section_title(
        "Pipeline and controls",
        "The Streamlit interface is the operations layer. The supplied SRC modules remain responsible for inference, fallback handling and policy ranking.",
    )
    steps = [
        ("01", "Candidate intake", "Read the uploaded CSV and check event IDs, account IDs, timestamps, positive amounts and duplicate identifiers."),
        ("02", "Historical feature construction", "payment_inference_pipeline builds permitted features from strictly earlier transactions for the same account."),
        ("03", "Evidence verification", "day14_failure_handling checks historical event evidence IDs and source pointers. Incomplete evidence triggers a safe hold."),
        ("04", "Saved model inference", "Where the history and evidence checks pass, the frozen baseline and neural models calculate their scores and the selected component score."),
        ("05", "Policy eligibility", "day18_policy_queue applies the policy gate. Insufficient-history, evidence-incomplete and routine-policy records remain outside the review queue."),
        ("06", "Chronological ranking", "Eligible candidates are ranked by component score within chronological_block. A block needs at least ten eligible candidates before top-ten selection."),
        ("07", "Human review", "Reviewers inspect payment context and evidence, update their review status and decide what action is appropriate. PayGuard does not automatically block payments."),
    ]
    for number, title, description in steps:
        st.markdown(
            f'<div class="pg-step"><div style="display:flex;gap:13px;align-items:flex-start;">'
            f'<div class="pg-step-no">{number}</div><div><div class="pg-step-title">{title}</div>'
            f'<div class="pg-step-copy">{description}</div></div></div></div>',
            unsafe_allow_html=True,
        )

    section_title("Connected source modules", "Loaded from the project's SRC directory.")
    modules = [
        ("payment_inference_pipeline.py", "Loads the historical ledger, past features, policy cards and saved model resources; constructs features and performs model inference."),
        ("day14_failure_handling.py", "Validates candidate events, verifies historical evidence and handles insufficient-history or evidence-incomplete cases."),
        ("day18_policy_queue.py", "Applies the policy eligibility gate and ranks qualifying records within each chronological block."),
    ]
    st.dataframe(pd.DataFrame(modules, columns=["Source module", "Responsibility"]),
                 use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="pg-note">The component score is a prioritisation signal, not a calibrated probability of fraud. '
        'Reviewer status changes in this interface are operational annotations only; they do not alter model scores or policy outputs.</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# FOOTER
# -----------------------------------------------------------------------------

st.markdown(
    """
    <div class="pg-footer">
      <span>PAYGUARD / PAYMENT ANOMALY REVIEW ASSISTANT</span>
      <span>Decision support only · Human review required</span>
    </div>
    """,
    unsafe_allow_html=True,
)
