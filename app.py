"""Streamlit UI for RAG-AI-Agent."""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from config import PAPERS_DIR, settings
from src.answering import NOT_FOUND, build_sources, stream_answer
from src.ingestion import (
    IngestReport,
    delete_collection,
    get_collection_info,
    ingest_pdf,
    list_collections,
    set_collection_info,
    slugify_collection_name,
)
from src.rag_pipeline import clear_retrieval_caches, retrieve, warm_up
from src.tts import VOICES, autoplay_audio_html, text_to_speech_bytes

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def _warm_models() -> bool:
    """Load local embedding and cross-encoder models once per server process."""
    warm_up()
    return True


def init_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults: dict[str, object] = {
        "messages": [],
        "collection_name": None,
        "display_name": None,
        "domain": None,
        "agent_ready": False,
        "tts_enabled": False,
        "selected_voice": VOICES["en-female"],
        "models_warmed": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _collection_label(collection_name: str) -> str:
    info = get_collection_info(collection_name)
    display = info.get("display_name")
    if isinstance(display, str) and display.strip():
        return display.strip()
    return collection_name.replace("_", " ").title()


def render_create_expert() -> None:
    """Sidebar form to upload PDFs and index a new expert collection."""
    st.subheader("Configure your expert")
    expert_name = st.text_input("Expert name", placeholder="e.g. Dr. Insulino")
    domain = st.text_input("Domain / specialization", placeholder="e.g. diabetes research")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    build_disabled = not (expert_name.strip() and domain.strip() and uploaded_files)
    if not st.button("Build expert", type="primary", disabled=build_disabled):
        return

    collection_name = slugify_collection_name(expert_name)
    target_dir = PAPERS_DIR / collection_name
    target_dir.mkdir(parents=True, exist_ok=True)

    reports: list[IngestReport] = []
    for uploaded_file in uploaded_files:
        safe_filename = Path(uploaded_file.name).name
        file_path = target_dir / safe_filename
        file_path.write_bytes(uploaded_file.getbuffer())

        with st.status(f"Indexing {safe_filename}...", expanded=False) as status:
            try:
                report = ingest_pdf(file_path, collection_name)
                reports.append(report)
                if report.chunks > 0:
                    status.update(
                        label=f"{safe_filename}: {report.chunks} chunks indexed",
                        state="complete",
                    )
                else:
                    status.update(
                        label=f"{safe_filename}: no extractable text",
                        state="error",
                    )
            except Exception as exc:
                logger.exception("Ingestion failed for %s", safe_filename)
                reports.append(
                    IngestReport(
                        filename=safe_filename,
                        pages_loaded=0,
                        pages_skipped=0,
                        chunks=0,
                    )
                )
                status.update(label=f"{safe_filename}: failed ({exc})", state="error")

    st.dataframe(
        [
            {
                "File": r.filename,
                "Pages": r.pages_loaded,
                "Skipped": r.pages_skipped,
                "Chunks": r.chunks,
            }
            for r in reports
        ],
        use_container_width=True,
        hide_index=True,
    )

    total_chunks = sum(r.chunks for r in reports)
    if total_chunks <= 0:
        st.error("No text chunks could be extracted from the uploaded PDFs.")
        return

    set_collection_info(collection_name, expert_name.strip(), domain.strip())
    clear_retrieval_caches()

    st.session_state.collection_name = collection_name
    st.session_state.display_name = expert_name.strip()
    st.session_state.domain = domain.strip()
    st.session_state.agent_ready = True
    st.session_state.messages = []
    st.success(f"{expert_name.strip()} is ready ({total_chunks} chunks indexed).")
    st.rerun()


def render_load_expert() -> None:
    """Sidebar controls to load or safely delete an existing expert."""
    st.subheader("Your experts")
    existing = list_collections()
    if not existing:
        st.info("No experts yet. Create one first.")
        return

    selected = st.selectbox(
        "Select an expert",
        existing,
        format_func=_collection_label,
    )
    info = get_collection_info(selected)
    schema_version = info.get("schema_version")
    if not isinstance(schema_version, int) or schema_version < settings.ingestion_schema_version:
        st.warning(
            "This expert was indexed with an older schema. "
            "Rebuild it for 1-based page citations and neighbor expansion."
        )

    default_domain = info.get("domain") if isinstance(info.get("domain"), str) else ""
    domain = st.text_input(
        "Domain / specialization",
        value=default_domain,
        placeholder="e.g. diabetes research",
        key=f"load_domain_{selected}",
    )

    confirm_delete = st.checkbox(
        f"Confirm deleting '{_collection_label(selected)}'",
        key=f"confirm_delete_{selected}",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Load", type="primary", disabled=not domain.strip()):
            display_name = _collection_label(selected)
            if domain.strip() != default_domain:
                set_collection_info(selected, display_name, domain.strip())
            st.session_state.collection_name = selected
            st.session_state.display_name = display_name
            st.session_state.domain = domain.strip()
            st.session_state.agent_ready = True
            st.session_state.messages = []
            st.rerun()

    with col2:
        if st.button("Delete", type="secondary", disabled=not confirm_delete):
            delete_collection(selected)
            clear_retrieval_caches()
            if st.session_state.collection_name == selected:
                st.session_state.collection_name = None
                st.session_state.display_name = None
                st.session_state.domain = None
                st.session_state.agent_ready = False
                st.session_state.messages = []
            st.warning(f"Deleted {_collection_label(selected)}")
            st.rerun()


def render_active_expert_settings() -> None:
    """Sidebar controls shown once an expert collection is active."""
    if not st.session_state.agent_ready:
        return

    if not st.session_state.models_warmed:
        with st.spinner("Warming up local retrieval models..."):
            _warm_models()
        st.session_state.models_warmed = True

    st.divider()
    active_label = st.session_state.display_name or _collection_label(
        st.session_state.collection_name
    )
    st.success(f"Active: {active_label}")
    st.caption(f"Domain: {st.session_state.domain}")

    st.session_state.tts_enabled = st.toggle(
        "Voice responses",
        value=bool(st.session_state.tts_enabled),
        help="Read answers aloud automatically via Edge TTS",
    )

    if st.session_state.tts_enabled:
        voice_keys = list(VOICES.keys())
        current_key = next(
            (k for k, v in VOICES.items() if v == st.session_state.selected_voice),
            voice_keys[0],
        )
        selected_voice_key = st.selectbox(
            "Voice",
            options=voice_keys,
            index=voice_keys.index(current_key),
            format_func=lambda x: x.replace("-", " ").title(),
        )
        st.session_state.selected_voice = VOICES[selected_voice_key]

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


def render_sidebar() -> None:
    """Render the full sidebar navigation and controls."""
    with st.sidebar:
        st.title("🌵 RAG-AI-Agent")
        st.caption("Document Intelligence & CRAG Pipeline")
        st.divider()

        mode = st.radio("Mode", ["Create new expert", "Load existing expert"])
        st.divider()

        if mode == "Create new expert":
            render_create_expert()
        else:
            render_load_expert()

        render_active_expert_settings()


def render_welcome() -> None:
    """Render the landing screen when no expert is loaded."""
    st.title("Welcome to 🌵 RAG-AI-Agent")
    st.subheader("Grounded PDF Q&A with multi-stage agentic retrieval")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info(
            "📄 **Upload text PDFs**\n\n"
            "Splits pages with 1-based page metadata, contextual headers, and idempotent upserts."
        )
    with col2:
        st.info(
            "🔍 **CRAG retrieval pipeline**\n\n"
            "Query planning, HyDE, BM25 + MMR fusion, cross-encoder reranking, and abstention."
        )
    with col3:
        st.info(
            "🎙️ **Citations & optional voice**\n\n"
            "Every answer cites `(file, p. X)` with an inspectable retrieval trace and Edge TTS."
        )

    st.divider()
    st.markdown("**Get started:** Use the sidebar to create or load an expert.")


def render_sources(sources: list[dict]) -> None:
    """Render numbered source citations inside a collapsible expander."""
    if not sources:
        return
    with st.expander("Sources", expanded=False):
        for src in sources:
            bits = [f"[{src['index']}] **{src['filename']}** — p. {src['page']}"]
            rerank = src.get("rerank_score")
            grade = src.get("relevance_grade")
            if isinstance(rerank, (int, float)):
                bits.append(f"rerank {rerank:.3f}")
            if isinstance(grade, (int, float)):
                bits.append(f"grade {grade:.2f}")
            st.caption(" · ".join(bits))
            st.caption(f"> {src['excerpt']}")


def render_trace(trace: dict | None) -> None:
    """Render retrieval diagnostics and stage timings."""
    if not trace:
        return
    with st.expander("🔎 How this answer was found", expanded=False):
        st.caption(f"**Rewritten query:** {trace.get('rewritten_query', '')}")
        st.caption(f"**Step-back query:** {trace.get('step_back_query', '')}")
        sub_queries = trace.get("sub_queries") or []
        if sub_queries:
            st.caption("**Sub-queries:** " + " | ".join(sub_queries))

        st.caption(
            f"**Counts:** {trace.get('candidates', 0)} fused → "
            f"{trace.get('reranked', 0)} reranked → "
            f"{trace.get('graded', 0)} graded "
            f"(abstained: {trace.get('abstained', False)})"
        )
        timings = trace.get("timings") or []
        if timings:
            timing_str = " · ".join(f"{t['name']} {t['ms']:.0f}ms" for t in timings)
            st.caption(f"**Timings:** {timing_str}")


def _play_tts_if_enabled(answer_text: str) -> None:
    if not (st.session_state.tts_enabled and answer_text):
        return
    with st.spinner("Generating voice..."):
        try:
            audio = text_to_speech_bytes(answer_text, voice=st.session_state.selected_voice)
            if audio:
                components.html(autoplay_audio_html(audio), height=0)
        except Exception as exc:
            logger.warning("TTS playback failed: %s", exc)


def handle_question(prompt: str) -> None:
    """Retrieve grounded context, stream the response, and record history."""
    prior = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    sources: list[dict] = []
    trace_dict: dict | None = None
    answer_text = ""

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                result = retrieve(
                    prompt,
                    st.session_state.collection_name,
                    history=prior,
                )
            trace_dict = result.trace.to_dict()

            if not result.documents:
                answer_text = NOT_FOUND
                st.markdown(answer_text)
            else:
                answer_text = st.write_stream(
                    stream_answer(
                        prompt,
                        result.documents,
                        st.session_state.domain,
                        prior,
                    )
                )
                sources = build_sources(result.documents)

            render_sources(sources)
            render_trace(trace_dict)
            _play_tts_if_enabled(answer_text)
        except Exception:
            logger.exception("Question handling failed")
            answer_text = (
                "Something went wrong while answering your question. "
                "Please check your API configuration and try again."
            )
            st.error(answer_text)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer_text,
            "sources": sources,
            "trace": trace_dict,
        }
    )


def main() -> None:
    """Entry point for the Streamlit application."""
    st.set_page_config(
        page_title="RAG-AI-Agent",
        page_icon="🌵",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    render_sidebar()

    if not st.session_state.agent_ready:
        render_welcome()
        return

    expert_display = st.session_state.display_name or _collection_label(
        st.session_state.collection_name
    )
    st.title(f"🧠 {expert_display}")
    st.caption(f"Specialized in: {st.session_state.domain}")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            render_sources(message.get("sources") or [])
            render_trace(message.get("trace"))

    prompt = st.chat_input("Ask your expert anything...")
    if prompt:
        handle_question(prompt)


if __name__ == "__main__":
    main()
