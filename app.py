"""Full-corpus Streamlit demo for Khmer education policy RAG."""

import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pipeline import ask, DATASET
from retrieve import read_jsonl

MODEL = "qwen2.5:3b"
CANDIDATE_K = 10
EVIDENCE_K = 3

EXAMPLES = [
    "តើកំណែទម្រង់ទី៧ផ្តោតលើអ្វី?",
    "តើយុទ្ធសាស្ត្រទី៧នៃផែនការសកម្មភាពស្តីពីការអប់រំបរិយាបន្នផ្តោតលើអ្វី?",
    "តើលេខសម្ងាត់ WiFi របស់ក្រសួងអប់រំជាអ្វី?",
]

st.set_page_config(
    page_title="Khmer Education Policy AI",
    page_icon=":material/school:",
    layout="wide",
)


@st.cache_data
def load_passages(path, modified):
    return read_jsonl(Path(path))


def clear_answer():
    st.session_state.pop("result", None)


st.title("Khmer Education Policy AI")
st.caption(
    "Khmer question answering using hybrid retrieval, "
    "local language models and source citations."
)

if not DATASET.exists():
    st.error("Processed dataset not found.")
    st.code(str(DATASET))
    st.info(
        "Run the PDF ingestion, quality screening "
        "and chunking pipeline first."
    )
    st.stop()

passages = load_passages(
    str(DATASET),
    DATASET.stat().st_mtime_ns
)

if not passages:
    st.error("The processed dataset is empty.")
    st.stop()

documents = {
    p["document_id"]: p["document_title"]
    for p in passages
}

pages = {
    (p["document_id"], p["pdf_page"])
    for p in passages
}

col1, col2, col3 = st.columns(3)

col1.metric("Documents", len(documents))
col2.metric("Indexed pages", len(pages))
col3.metric("Passages", len(passages))

with st.sidebar:
    st.header("System configuration")

    configuration = st.selectbox(
        "RAG configuration",
        ["R01", "R03"],
        format_func=lambda value: {
            "R01": "R01 - Lightweight Hybrid RAG",
            "R03": "R03 - Enhanced Hybrid RAG"
        }[value],
        on_change=clear_answer
    )

    if configuration == "R03":
        st.info(
            "Enhanced semantic reranking and numerical "
            "grounding. Higher memory and latency requirements."
        )

    scope = st.selectbox(
        "Document scope",
        ["All documents"] + list(documents),
        format_func=lambda value: documents.get(value, value),
        on_change=clear_answer
    )

    st.divider()

    st.markdown("**Retrieval:** Hybrid")
    st.markdown("**Lexical:** Character trigrams")
    st.markdown("**Embedding:** BGE-M3")
    st.markdown("**Reranking:** Section + page diversity")

    if configuration == "R03":
        st.markdown("**Semantic reranker:** BGE Reranker V2 M3")
        st.markdown("**Numerical grounding:** Enhanced")
    else:
        st.markdown("**Semantic reranker:** Disabled")
        st.markdown("**Numerical grounding:** Standard")
    st.markdown(f"**Candidates:** {CANDIDATE_K}")
    st.markdown(f"**Evidence budget:** {EVIDENCE_K}")
    st.markdown(f"**Generator:** `{MODEL}`")
    st.markdown(f"**Verifier:** `{MODEL}`")
    st.markdown("**Inference retries:** 1")

    with st.expander("Example questions", expanded=True):
        for example in EXAMPLES:
            st.write(example)

    st.warning(
        "Academic prototype. OCR and generated answers "
        "may contain errors. Verify important information "
        "against the original documents."
    )

selected = [
    p for p in passages
    if scope == "All documents"
    or p["document_id"] == scope
]

st.caption(
    f"Searching {len(selected):,} passages "
    f"within the selected document scope."
)

with st.form("question_form"):
    question = st.text_area(
        "Ask a question in Khmer",
        placeholder="សួរអំពីគោលនយោបាយអប់រំ...",
        height=100,
        key="question"
    )

    submitted = st.form_submit_button(
        "Ask question",
        icon=":material/search:",
        type="primary",
        width="stretch"
    )

if submitted:
    clear_answer()

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        with st.spinner(
            "Retrieving evidence, generating and checking answer..."
        ):
            started = time.perf_counter()

            try:
                result = ask(
                    question.strip(),
                    selected,
                    model=MODEL,
                    candidate_k=CANDIDATE_K,
                    evidence_k=EVIDENCE_K,
                    configuration=configuration
                )

                result["latency"] = (
                    time.perf_counter() - started
                )

                st.session_state.result = result

            except Exception as exc:
                st.error(f"Application error: {exc}")

result = st.session_state.get("result")

if result is not None:
    st.divider()
    st.subheader("Answer")
    st.caption(result["question"])
    st.caption(
        f"Configuration: {result['configuration']}"
    )

    reranking = result.get("reranking")

    if reranking:
        with st.expander("Semantic reranking diagnostics"):
            st.write("Model:", reranking["model"])
            st.metric(
                "Model loading",
                f"{reranking['loading_seconds']:.2f}s"
            )
            st.metric(
                "Reranking inference",
                f"{reranking['inference_seconds']:.2f}s"
            )

    status = result["status"]

    if status == "error":
        st.error(
            "Technical inference failure. "
            "Please check Ollama and try again."
        )
        st.caption(result["error"])

    elif status == "abstained":
        st.warning(result["answer"])
        st.caption(
            "The system could not establish sufficient "
            "support for an answer."
        )

    else:
        with st.container(border=True):
            st.markdown(result["answer"])
            st.caption(
                "Passed automated grounding verification. "
                "This does not guarantee factual correctness."
            )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Candidates",
        len(result["candidates"])
    )
    c2.metric(
        "Selected evidence",
        len(result["evidence"])
    )
    c3.metric(
        "Citations",
        len(result["sources"])
    )
    c4.metric(
        "Response time",
        f"{result['latency']:.1f}s"
    )

    st.caption(
        f"Processing attempts: {result['attempts']}"
    )

    if result["sources"]:
        st.subheader("Cited evidence")

        for i, passage in enumerate(
            result["sources"], 1
        ):
            with st.expander(
                f"[{i}] {passage['document_title']} "
                f"— PDF page {passage['pdf_page']}",
                expanded=True
            ):
                st.write(passage["text"])

                st.caption(
                    f"Passage ID: {passage['passage_id']}"
                )

                method = passage.get(
                    "extraction_method", "unknown"
                )

                st.caption(f"Extraction: {method}")

                confidence = passage.get("ocr_confidence")

                if confidence is not None:
                    st.caption(
                        f"OCR engine confidence: {confidence}%"
                    )

                if passage.get("review_status") != "verified":
                    st.warning(
                        "Source extraction has not been "
                        "manually verified."
                    )

                if passage.get("source_url"):
                    st.link_button(
                        "Open original source",
                        passage["source_url"]
                    )

    if result["candidates"]:
        with st.expander("Retrieval diagnostics"):
            st.dataframe(
                [
                    {
                        "Rank": i,
                        "Document": p["document_title"],
                        "PDF page": p["pdf_page"],
                        "Score": round(float(score), 4),
                        "Passage ID": p["passage_id"]
                    }
                    for i, (p, score) in enumerate(
                        result["candidates"], 1
                    )
                ],
                hide_index=True,
                width="stretch"
            )

            st.caption(
                "Scores are retrieval ranking scores, "
                "not answer confidence probabilities."
            )
