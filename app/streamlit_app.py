"""Contract Risk Review demo app.

Runs the real project pipeline end to end on one contract:
  clean -> chunk (450/50) -> BERT clause detection -> stage-5 risk flag rules -> four-signal score -> triage

Run from the repo root:
    .venv/Scripts/python -m streamlit run app/streamlit_app.py
"""
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from hybrid_integration.auto_assessor import (  # noqa: E402
    assess_contract, clean_contract_text, load_contract_texts, triage)
from risk_scoring.engine import FLAGS, SIGNALS, default_config, score_contracts  # noqa: E402

MODEL_DIR = REPO / "model"
PIPE = REPO / "outputs" / "pipeline"
CHUNK_SIZE, OVERLAP, MAX_LENGTH = 450, 50, 512
STEP = CHUNK_SIZE - OVERLAP

FLAG_LABELS = {
    "missing_liability": "Missing limitation of liability",
    "missing_indemnification": "Missing indemnification",
    "missing_ip_ownership": "Missing IP ownership terms",
    "uncapped_liability": "Uncapped liability",
    "open_ended_indemnification": "Open-ended indemnification",
    "one_sided_termination": "One-sided termination right",
    "renewal_without_notice": "Auto-renewal without notice",
    "ambiguous_ip_ownership": "Ambiguous IP ownership",
}
SIGNAL_LABELS = {
    "missing_protections": "Missing protections",
    "financial_exposure": "Financial exposure",
    "one_sided_rights": "One-sided rights",
    "renewal_ip_clarity": "Renewal / IP clarity",
}
STATUS_ICON = {"present": "🔴", "unknown": "🟡", "absent": "🟢", "not_applicable": "⚪"}
STATUS_TEXT = {"present": "Risk present", "unknown": "Needs human review", "absent": "No risk found",
               "not_applicable": "Not applicable"}
LEVEL_COLOR = {"High": "#d64545", "Medium": "#e0a030", "Low": "#3a9a5b", None: "#7a7a7a"}
TRIAGE_TEXT = {
    "auto_classified": "Auto-classified: every flag resolved",
    "auto_classified_unknowns_immaterial": "Auto-classified: open flags can't change the rating",
    "human_review": "Sent to human review",
}
# Contracts used in the presentation script, pinned to the top of the dropdown.
# Labels are neutral on purpose so the audience doesn't see the outcome before the click.
FEATURED = {
    "BABCOCK_WILCOXENTERPRISES,INC_08_04_2015-EX-10.17-INTELLECTUAL PROPERTY AGREEMENT between THE BABCOCK _ WILCOX COMPANY and BABCOCK _ WILCOX ENTERPRISES, INC.": "Demo 1",
    "AFSALABANCORPINC_08_01_1996-EX-1.1-AGENCY AGREEMENT": "Demo 2",
    "AIRSPANNETWORKSINC_04_11_2000-EX-10.5-Distributor Agreement": "Demo 3",
}

st.set_page_config(page_title="Contract Risk Review", page_icon="📄", layout="wide")


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_data
def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data
def test_texts():
    return load_contract_texts("test", REPO)


@st.cache_data
def saved_detections():
    return {c["contract_id"]: c for c in load_json(PIPE / "detections_test.json")["contracts"]}


@st.cache_resource(show_spinner="Loading the fine-tuned BERT model…")
def load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()
    labels = load_json(MODEL_DIR / "labels.json")
    thresholds = load_json(PIPE / "eval" / "thresholds.json")
    return tok, model, labels, thresholds, device


# ---------------------------------------------------------------------------
# Pipeline (same logic as notebooks/milestone3_task2a_detections.ipynb)
# ---------------------------------------------------------------------------
def chunk_contract(text, tok):
    enc = tok(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    chunks = []
    for start in range(0, len(ids), STEP):
        window = ids[start:start + CHUNK_SIZE]
        model_text = tok.decode(window, skip_special_tokens=True)
        final = tok.encode(model_text, add_special_tokens=False, truncation=True, max_length=CHUNK_SIZE)
        model_text = tok.decode(final, skip_special_tokens=True)
        end = min(start + CHUNK_SIZE, len(ids))
        cs, ce = offsets[start][0], offsets[end - 1][1]
        chunks.append({"chunk_id": len(chunks), "char_start": cs, "char_end": ce,
                       "model_text": model_text, "evidence_text": text[cs:ce]})
        if start + CHUNK_SIZE >= len(ids):
            break
    return chunks


def run_bert(contract_id, text, split):
    import torch
    tok, model, labels, thresholds, device = load_model()
    chunks = chunk_contract(text, tok)
    detections = []
    with torch.no_grad():
        for i in range(0, len(chunks), 16):
            batch = chunks[i:i + 16]
            enc = tok([c["model_text"] for c in batch], truncation=True, padding="max_length",
                      max_length=MAX_LENGTH, return_tensors="pt").to(device)
            probs = torch.sigmoid(model(**enc).logits.float()).cpu().numpy()
            for c, p in zip(batch, probs):
                for j, label in enumerate(labels):
                    if p[j] >= thresholds[label]:
                        detections.append({
                            "category": label, "chunk_id": c["chunk_id"],
                            "char_start": c["char_start"], "char_end": c["char_end"],
                            "text": c["evidence_text"], "probability": round(float(p[j]), 4),
                            "threshold": thresholds[label]})
    detections.sort(key=lambda d: (d["category"], -d["probability"]))
    return {"contract_id": contract_id, "split": split, "chunks_scanned": len(chunks),
            "categories_detected": sorted({d["category"] for d in detections}), "detections": detections}


def assess_and_score(contract, text):
    record = {
        "record_id": f"{contract['split']}:{contract['contract_id']}", "contract_id": contract["contract_id"],
        "category": "Full-contract risk triage", "text": text, "source": "streamlit demo",
        "split": contract["split"], "assessments": assess_contract(contract, text),
    }
    scored, _ = score_contracts([record], default_config())
    return record, scored[0], triage(scored, [record])[0]


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def risk_badge(level, label=None):
    color = LEVEL_COLOR.get(level, "#7a7a7a")
    text = label or (f"{level} risk" if level else "Needs review")
    return (f"<span style='background:{color};color:white;padding:6px 16px;border-radius:6px;"
            f"font-weight:700;font-size:1.4rem'>{html.escape(text)}</span>")


def highlight(text, quotes):
    """Escape the contract text and wrap every evidence quote in <mark>."""
    spans = []
    for q in quotes:
        for m in re.finditer(re.escape(q), text):
            spans.append((m.start(), m.end()))
    spans.sort()
    out, pos = [], 0
    for s, e in spans:
        if s < pos:
            continue
        out.append(html.escape(text[pos:s]))
        out.append(f"<mark style='background:#ffe08a;color:black'>{html.escape(text[s:e])}</mark>")
        pos = e
    out.append(html.escape(text[pos:]))
    return "".join(out)


def show_result(contract, text, record, scored, row):
    level = row["risk_level"]
    st.markdown("### Result")
    c1, c2, c3 = st.columns([1.3, 1, 1.6])
    with c1:
        st.markdown(risk_badge(level), unsafe_allow_html=True)
    with c2:
        if scored["score"] is not None:
            st.metric("Risk score (0–100)", f"{scored['score']:.0f}")
        else:
            st.metric("Risk score range", f"{scored['score_lower']:.0f} – {scored['score_upper']:.0f}")
    with c3:
        st.metric("Triage decision", TRIAGE_TEXT[row["status"]])
    if row["review_reason"]:
        st.warning(f"**Why a human needs to look:** {row['review_reason']}")
    if row["critical_overrides"]:
        names = ", ".join(FLAG_LABELS[f] for f in row["critical_overrides"])
        st.error(f"**Automatic High (policy override):** {names}")

    st.markdown("#### The four risk signals")
    cols = st.columns(4)
    for col, (sig, flags) in zip(cols, SIGNALS.items()):
        v = scored["signals"][sig]
        with col:
            value = f"{v['lower']:.0%}" if v["lower"] == v["upper"] else f"{v['lower']:.0%}–{v['upper']:.0%}"
            st.metric(SIGNAL_LABELS[sig], value)
            st.progress(v["upper"] if v["lower"] == v["upper"] else v["lower"])
            st.caption(" · ".join(FLAG_LABELS[f] for f in flags))

    st.markdown("#### The eight risk flags")
    order = {"present": 0, "unknown": 1, "absent": 2, "not_applicable": 3}
    for flag in sorted(FLAGS, key=lambda f: order[record["assessments"][f]["status"]]):
        a = record["assessments"][flag]
        with st.expander(f"{STATUS_ICON[a['status']]} **{FLAG_LABELS[flag]}**: {STATUS_TEXT[a['status']]}",
                         expanded=a["status"] in ("present", "unknown")):
            st.write(a["rationale"])
            if a.get("evidence"):
                st.markdown("**Evidence (exact contract wording):**")
                st.markdown(f"> {a['evidence']}")
            for cand in a.get("evidence_candidates") or []:
                st.markdown("**Candidate wording for the reviewer:**")
                st.markdown(f"> {cand}")

    st.markdown("#### What the BERT model detected")
    dets = contract["detections"]
    st.caption(f"{contract['chunks_scanned']} chunks scanned · {len(contract['categories_detected'])} of 41 "
               f"clause types detected · {len(dets)} detections above their tuned threshold")
    if dets:
        df = (pd.DataFrame(dets).groupby("category")
              .agg(chunks=("chunk_id", "nunique"), max_probability=("probability", "max"),
                   threshold=("threshold", "first"))
              .sort_values("max_probability", ascending=False).reset_index())
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"max_probability": st.column_config.ProgressColumn(
                         "max probability", min_value=0, max_value=1, format="%.2f")})

    with st.expander("Full contract text (evidence highlighted)"):
        quotes = [a["evidence"] for a in record["assessments"].values() if a.get("evidence")]
        st.markdown(f"<div style='white-space:pre-wrap;font-family:Georgia,serif;font-size:0.9rem;"
                    f"max-height:600px;overflow-y:auto'>{highlight(text, quotes)}</div>",
                    unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
st.title("Contract Risk Review")
st.caption("Break Through Tech AI Studio × Accenture · BERT clause detection + explainable risk triage on CUAD contracts")

tab_analyze, tab_results, tab_model, tab_how = st.tabs(
    ["Analyze a contract", "Test-set results", "Model performance", "How it works"])

with tab_analyze:
    source = st.radio("Contract source", ["Example from the test set", "Paste or upload your own"], horizontal=True)
    if source == "Example from the test set":
        texts = test_texts()
        ids = sorted(texts)
        featured = [i for i in FEATURED if i in texts]
        options = featured + [i for i in ids if i not in FEATURED]
        cid = st.selectbox("Contract", options, format_func=lambda i: f"{FEATURED[i]}: {i}" if i in FEATURED else i)
        live = st.toggle("Run the BERT model live (otherwise use saved detections)", value=False)
        if st.button("Analyze contract", type="primary"):
            text = texts[cid]
            with st.spinner("Running BERT on every chunk…" if live else "Assessing risk flags…"):
                contract = run_bert(cid, text, "test") if live else saved_detections()[cid]
                st.session_state["result"] = (contract, text, *assess_and_score(contract, text))
    else:
        name = st.text_input("Contract name", "My contract")
        up = st.file_uploader("Upload a .txt file", type=["txt"])
        pasted = st.text_area("…or paste contract text", height=200)
        raw = up.read().decode("utf-8", errors="replace") if up else pasted
        if st.button("Analyze contract", type="primary", disabled=not raw.strip()):
            text = clean_contract_text(raw)
            with st.spinner("Running BERT on every chunk…"):
                contract = run_bert(name, text, "synthetic")  # engine only accepts CUAD splits or "synthetic"
                st.session_state["result"] = (contract, text, *assess_and_score(contract, text))
    if "result" in st.session_state:
        st.divider()
        st.markdown(f"**{st.session_state['result'][0]['contract_id']}**")
        show_result(*st.session_state["result"])

with tab_results:
    tri = load_json(PIPE / "auto_triage_test.json")
    s = tri["summary"]
    n = s["contracts"]
    auto = n - s["status"].get("human_review", 0)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test contracts", n)
    c2.metric("Auto-classified", f"{auto} ({auto / n:.0%})")
    c3.metric("Sent to human review", s["status"].get("human_review", 0))
    c4.metric("High risk", s["risk_level"].get("High", 0))
    l, r = st.columns(2)
    with l:
        st.markdown("**Risk level**")
        lv = pd.Series(s["risk_level"]).reindex(["Low", "Medium", "High", "needs_review"]).fillna(0)
        st.bar_chart(lv.rename(index={"needs_review": "Needs review"}), color="#4a6fa5")
    with r:
        st.markdown("**Flag outcomes across all contracts**")
        fs = pd.DataFrame(s["flag_status"]).T.fillna(0).rename(index=FLAG_LABELS)
        fs = fs.reindex(columns=["present", "unknown", "absent", "not_applicable"]).fillna(0)
        st.bar_chart(fs, horizontal=True, color=["#d64545", "#e0a030", "#3a9a5b", "#bbbbbb"])
    st.markdown("**All test contracts**")
    df = pd.DataFrame([{"contract": c["contract_id"], "risk": c["risk_level"] or "Needs review",
                        "decision": TRIAGE_TEXT[c["status"]],
                        "score range": f"{c['score_lower']:.0f}–{c['score_upper']:.0f}",
                        "flags raised": ", ".join(FLAG_LABELS[f["flag"]] for f in c["findings"] if f["status"] == "present")}
                       for c in tri["contracts"]])
    pick = st.multiselect("Filter by risk", ["High", "Medium", "Low", "Needs review"])
    st.dataframe(df[df["risk"].isin(pick)] if pick else df, hide_index=True, width="stretch")

with tab_model:
    summ = pd.read_csv(PIPE / "eval" / "summary.csv")
    st.markdown("**Clause detection: fine-tuned BERT vs. TF-IDF baseline** (same 450-token chunks)")
    st.dataframe(summ, hide_index=True, width="stretch")
    st.caption("micro/macro F1 are measured per chunk. Contract recall is the share of contracts where at least one "
               "true clause was found. BERT thresholds were tuned per category on the validation set.")
    per = pd.read_csv(PIPE / "eval" / "per_category_test.csv")
    st.markdown("**F1 by clause type (test set)**")
    top = st.slider("Show the most common categories", 5, len(per), 20)
    chart = per.sort_values("test_support", ascending=False).head(top).set_index("category")[["bert_f1", "tfidf_f1"]]
    st.bar_chart(chart.rename(columns={"bert_f1": "BERT", "tfidf_f1": "TF-IDF"}), horizontal=True,
                 stack=False, color=["#4a6fa5", "#e0a030"], height=max(300, top * 28))

with tab_how:
    st.markdown("""
| Stage | What happens | Code |
|---|---|---|
| 1. Clean | Normalise whitespace so quotes match the contract exactly | `auto_assessor.clean_contract_text` |
| 2. Chunk | Split into overlapping 450-token windows (50 overlap) | `milestone3_task2a_detections.ipynb` |
| 3. Detect | Fine-tuned `bert-base-uncased` scores 41 CUAD clause types per chunk; per-category thresholds tuned on validation | `model/` |
| 4. Assess | Rules combine detections with sentence-level cues and a full-text search to resolve 8 risk flags as present / absent / not applicable / unknown, each with a rationale and an exact quote | `hybrid_integration/auto_assessor.py` |
| 5. Score | Flags are grouped into 4 signals; score = weighted mean × 100. Medium ≥ 25, High ≥ 60. Uncapped liability or missing indemnification force High | `risk_scoring/engine.py` |
| 6. Triage | If the unknown flags can't change the rating, it's auto-classified; otherwise it goes to a human with the reason | `auto_assessor.triage` |

**Design principles**
- **Explainable:** every flag carries a rationale and exact contract wording.
- **Honest about uncertainty:** unknown is never treated as safe; the score becomes a range and the contract is escalated if the range spans buckets.
- **Model confidence ≠ legal severity:** probabilities decide *where* clauses are, rules decide *what they mean*.
- **Provisional calibration:** weights and thresholds are starting points pending advisor ratings.
""")
