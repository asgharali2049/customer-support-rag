"""Streamlit application entry point for the customer-support research system."""

from __future__ import annotations

import logging
from pathlib import Path
from collections import Counter

import streamlit as st

from abstention.service import ABSTENTION_MESSAGE, answer_question
from config.settings import settings
from evaluation.experiments import VARIANTS
from evaluation.calibration import load_questions
from services.app_logic import (
    get_system_status,
    load_experiment_report,
    resolve_source_file,
)

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Archer AX55 Support Research",
    page_icon="📚",
    layout="wide",
)


def _render_sources(sources: list[dict[str, object]]) -> None:
    if not sources:
        st.info("No source chunks were retrieved for this question.")
        return
    for rank, source in enumerate(sources, start=1):
        filename = str(source["source_filename"])
        page_number = int(source["page_number"])
        score = float(source["similarity_score"])
        with st.expander(
            f"{rank}. {filename} · page {page_number} · similarity {score:.3f}"
        ):
            st.caption(f"Chunk ID: {source['chunk_id']}")
            st.caption(f"Document ID: {source['document_id']}")
            st.caption(f"Relative path: {source['relative_path']}")
            st.caption(f"Document group: {source['document_group']}")
            st.code(str(source["chunk_text"]), language=None)
            source_path = resolve_source_file(
                settings.project_root, str(source["relative_path"])
            )
            if source_path is not None and source_path.suffix.lower() == ".pdf":
                st.download_button(
                    "Download original PDF",
                    data=source_path.read_bytes(),
                    file_name=source_path.name,
                    mime="application/pdf",
                    key=f"download-{source['chunk_id']}",
                )
            elif source_path is None:
                st.caption("Original source file is not available in this workspace.")


def _render_chat() -> None:
    st.header("Customer support chat")
    st.write(
        "Ask about the router documentation. Answers are generated only after "
        "retrieval passes the configured relevance threshold."
    )
    with st.form("question-form", clear_on_submit=False):
        question = st.text_area(
            "Your question",
            placeholder="For example: How do I log in to the router web interface?",
            height=100,
        )
        submitted = st.form_submit_button("Ask the documentation", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Enter a question before submitting.")
        else:
            try:
                with st.spinner("Searching the documentation and preparing a response..."):
                    response = answer_question(question.strip())
                st.session_state["latest_response"] = response
                st.session_state["latest_question"] = question.strip()
            except (FileNotFoundError, ValueError, OSError, RuntimeError) as error:
                logger.exception("Could not answer question")
                st.session_state.pop("latest_response", None)
                st.error(f"The support service could not complete this request: {error}")
            except Exception:
                logger.exception("Unexpected support service failure")
                st.session_state.pop("latest_response", None)
                st.error("An unexpected service error occurred. Check the application logs.")

    response = st.session_state.get("latest_response")
    if not isinstance(response, dict):
        return

    answered = not response["abstained"] and response["generation_status"] == "success"
    if response["abstained"]:
        st.warning("Status: abstained")
        st.markdown(f"**{ABSTENTION_MESSAGE}**")
    elif answered:
        st.success("Status: answered")
    else:
        st.error(f"Generation status: {response['generation_status']}")

    answer_column, details_column = st.columns([3, 1])
    with answer_column:
        st.subheader("Generated response")
        st.markdown(str(response["answer"]))
        st.caption(str(response["reason"]))
    with details_column:
        st.metric("Configured threshold", f"{response['threshold_used']:.2f}")
        maximum_score = max(response["similarity_scores"], default=None)
        st.metric(
            "Highest similarity",
            f"{maximum_score:.3f}" if maximum_score is not None else "No results",
        )
        st.caption("Similarity is a relevance signal, not a probability or proof.")

    st.subheader("Retrieved evidence")
    _render_sources(response["retrieved_sources"])


def _render_system_information(status: dict[str, object]) -> None:
    st.header("System information")
    first, second, third = st.columns(3)
    first.metric("Indexed chunks", status["indexed_chunks"] or 0)
    second.metric("Top-K", status["top_k"])
    third.metric("Similarity threshold", f"{status['similarity_threshold']:.2f}")
    st.write(f"**Embedding model:** `{status['embedding_model']}`")
    st.write(f"**Ollama model:** `{status['ollama_model']}`")
    st.write(f"**FAISS index:** {status['index_status']}")
    if status["ollama_model_available"]:
        st.success(f"Ollama available: {status['ollama_model']}")
    elif status["ollama_available"]:
        st.warning(str(status["ollama_status"]))
    else:
        st.warning(f"Ollama unavailable: {status['ollama_status']}")


def _render_evaluation_dashboard() -> None:
    st.header("Evaluation dashboard")
    evaluation_dir = settings.threshold_evaluation_dir
    report_path = evaluation_dir / "experiment_results.json"
    report = load_experiment_report(report_path)
    validation_path = settings.evaluation_data_dir / "validation.jsonl"
    test_path = settings.evaluation_data_dir / "test.jsonl"
    candidate_path = settings.evaluation_data_dir / "candidate_questions.jsonl"

    st.subheader("Dataset and annotation status")
    available_splits = validation_path.is_file() and test_path.is_file()
    if available_splits:
        try:
            validation = load_questions(validation_path)
            test = load_questions(test_path)
        except (OSError, ValueError) as error:
            st.error(f"Could not validate evaluation split files: {error}")
            return
        st.write(f"Validation questions: **{len(validation)}** · Test questions: **{len(test)}**")
        distribution = []
        for category in ("answerable", "unanswerable", "partial"):
            distribution.append(
                {
                    "Category": category,
                    "Validation": sum(row["category"] == category for row in validation),
                    "Test": sum(row["category"] == category for row in test),
                    "Total": sum(
                        row["category"] == category for row in [*validation, *test]
                    ),
                }
            )
        st.dataframe(distribution, use_container_width=True, hide_index=True)
        pending_count = sum(
            row.get("review_status", "pending") != "verified"
            for row in [*validation, *test]
        )
        st.write(
            f"Annotation review: **{len(validation) + len(test) - pending_count} verified**, "
            f"**{pending_count} pending**."
        )
        if pending_count:
            st.warning(
                "These are AI-assisted candidates pending human review. Any "
                "metrics below are provisional, not verified empirical results."
            )
    elif candidate_path.is_file():
        try:
            candidates = load_questions(candidate_path)
        except (OSError, ValueError) as error:
            st.error(f"Could not validate candidate dataset: {error}")
            return
        counts = Counter(row["category"] for row in candidates)
        st.write(f"AI-assisted candidate questions: **{len(candidates)}**")
        st.dataframe(
            [
                {"Category": category, "Questions": counts.get(category, 0)}
                for category in ("answerable", "unanswerable", "partial")
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.warning(
            "Validation/test split files are missing. Candidate records are "
            "pending human review and are not evaluation results."
        )
    else:
        st.info("No evaluation dataset has been generated.")

    if report is None:
        st.info(
            "Experiment report is pending. Run `python -m evaluation.experiments` "
            "after dataset generation."
        )
        return
    if not available_splits:
        st.info("Experiment results cannot be interpreted without both data splits.")
        return

    threshold_selection = report.get("threshold_selection")
    if isinstance(threshold_selection, dict):
        st.subheader("Validation threshold calibration")
        st.write(
            f"Selected threshold: **{threshold_selection.get('selected_threshold')}**"
        )
        st.caption(
            "Selected using validation data only. Objective: mean sufficient-"
            "evidence coverage and correct abstention rate, minus unsupported-"
            "answer rate. Test data was not used for selection."
        )
        validation_metrics = threshold_selection.get("validation_metrics")
        if isinstance(validation_metrics, list) and validation_metrics:
            selected = threshold_selection.get("selected_threshold")
            st.dataframe(
                [
                    {
                        **metric,
                        "selected": metric.get("threshold") == selected,
                    }
                    for metric in validation_metrics
                    if isinstance(metric, dict)
                ],
                use_container_width=True,
                hide_index=True,
            )

    if report.get("status") == "provisional_ai_assisted":
        st.warning(
            "PROVISIONAL: annotations are AI-assisted and pending human review. "
            "Coverage, abstention, and unsupported-answer metrics are exploratory "
            "only. Answer accuracy is reported only from explicit human judgments."
        )
    metrics_by_configuration = report["test_metrics"]
    table_rows = []
    chart_values: dict[str, dict[str, float]] = {}
    for configuration in VARIANTS:
        metrics = metrics_by_configuration.get(configuration)
        if not isinstance(metrics, dict):
            continue
        row: dict[str, object] = {"Configuration": configuration}
        chart_values[configuration] = {}
        for metric_name, label in (
            ("answer_accuracy", "Answer accuracy"),
            ("answer_coverage", "Answer coverage"),
            ("correct_abstention_rate", "Correct abstention rate"),
            ("unsupported_answer_rate", "Unsupported-answer rate"),
        ):
            metric = metrics.get(metric_name)
            value = metric.get("value") if isinstance(metric, dict) else None
            numerator = metric.get("numerator") if isinstance(metric, dict) else 0
            denominator = metric.get("denominator") if isinstance(metric, dict) else 0
            row[label] = (
                f"{value:.1%} ({numerator}/{denominator})"
                if isinstance(value, (float, int))
                else f"Pending human judgments ({numerator}/{denominator})"
            )
            if metric_name != "answer_accuracy" and isinstance(value, (float, int)):
                chart_values[configuration][label] = float(value)
        table_rows.append(row)
    st.subheader("Held-out test comparison")
    st.dataframe(table_rows, use_container_width=True, hide_index=True)
    if chart_values and any(chart_values.values()):
        st.bar_chart(chart_values, y_label="Rate")
    records = report.get("records", [])
    if isinstance(records, list):
        valid_records = [row for row in records if isinstance(row, dict)]
        pending_annotations = sum(
            row.get("annotation_review_status") != "verified"
            for row in valid_records
        )
        pending_answer_reviews = sum(
            row.get("answer_review_status") == "pending"
            for row in valid_records
        )
        st.caption(
            f"Experiment rows pending annotation review: {pending_annotations}; "
            f"generated answers pending human judgment: {pending_answer_reviews}."
        )
        review_rows = [
            {
                "Question ID": row.get("question_id"),
                "Configuration": row.get("configuration"),
                "Category": row.get("category"),
                "Outcome": row.get("evaluation_outcome"),
                "Annotation review": row.get("annotation_review_status"),
                "Answer review": row.get("answer_review_status"),
                "Predicted answer": row.get("predicted_answer"),
            }
            for row in valid_records
            if row.get("annotation_review_status") != "verified"
            or row.get("answer_review_status") == "pending"
            or row.get("generation_status") != "success"
        ]
        if review_rows:
            with st.expander(
                f"Unreviewed and uncertain experiment rows ({len(review_rows)})"
            ):
                st.dataframe(
                    review_rows, use_container_width=True, hide_index=True
                )


def main() -> None:
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    st.title("TP-Link Archer AX55 Documentation Support")
    st.caption(
        "University research prototype · evidence-grounded answers with "
        "similarity-threshold abstention"
    )
    try:
        status = get_system_status()
    except ValueError as error:
        st.error(f"Configuration error: {error}")
        return

    with st.sidebar:
        _render_system_information(status)

    chat_tab, evaluation_tab, about_tab = st.tabs(
        ["Customer support chat", "Evaluation", "About this system"]
    )
    with chat_tab:
        if status["indexed_chunks"] is None:
            st.warning(
                "The FAISS index is unavailable. Build it with "
                "`python -m retrieval.index` before asking questions."
            )
        _render_chat()
    with evaluation_tab:
        _render_evaluation_dashboard()
    with about_tab:
        st.header("Research prototype")
        st.write(
            "Retrieved passages are displayed separately from the generated "
            "answer. Similarity indicates semantic relevance; it does not "
            "establish factual correctness or sufficient evidence."
        )
        st.write(
            "The original PDF for a retrieved source can be downloaded from its "
            "evidence panel. Evaluation results appear only after annotated "
            "validation and held-out test datasets have been supplied."
        )


if __name__ == "__main__":
    main()
