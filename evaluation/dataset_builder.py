"""Generate AI-assisted question candidates and stratified evaluation splits."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable
from urllib.request import Request, urlopen

from config.settings import settings

logger = logging.getLogger(__name__)
SEED = 2026
CATEGORIES = ("answerable", "unanswerable", "partial")
TARGET_COUNTS = {"answerable": 60, "unanswerable": 20, "partial": 20}
VALIDATION_COUNTS = {"answerable": 18, "unanswerable": 6, "partial": 6}
ANSWERABLE_SCHEMA = {
    "type": "object",
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "chunk_id",
                    "question",
                    "expected_answer",
                ],
                "properties": {
                    "chunk_id": {"type": "string"},
                    "question": {"type": "string"},
                    "expected_answer": {"type": "string"},
                },
            },
        }
    },
}
UNANSWERABLE_SCHEMA = {
    "type": "object",
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["topic_id", "question"],
                "properties": {
                    "topic_id": {"type": "string"},
                    "question": {"type": "string"},
                },
            },
        }
    },
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            records.append(record)
    return records


def _ollama_json(prompt: str, response_schema: dict[str, Any]) -> dict[str, Any]:
    request_data = json.dumps(
        {
            "model": settings.ollama_model,
            "stream": False,
            "format": response_schema,
            "options": {"temperature": 0, "num_predict": 1200},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Produce only the requested JSON. These are unverified "
                        "AI-assisted research candidates. Never invent source "
                        "content, document identifiers, or page numbers."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")
    request = Request(
        f"{settings.ollama_base_url}/api/chat",
        data=request_data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=360) as response:
            response_data = json.loads(response.read().decode("utf-8"))
        content = response_data["message"]["content"]
        result = json.loads(content)
    except (OSError, TimeoutError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise RuntimeError(f"Ollama candidate generation failed: {error}") from error
    if not isinstance(result, dict) or not isinstance(result.get("items"), list):
        raise ValueError("Ollama returned a candidate response without an items list")
    return result


def _unique_page_chunks(
    chunks: list[dict[str, Any]],
    *,
    filename_marker: str,
    required_marker: str | None,
    count: int,
    seed: int,
    distinct_pages: bool = True,
) -> list[dict[str, Any]]:
    by_page: dict[tuple[str, int] | str, dict[str, Any]] = {}
    for chunk in chunks:
        filename = str(chunk.get("source_filename", ""))
        if filename_marker.lower() not in filename.lower():
            continue
        if required_marker and required_marker.lower() not in filename.lower():
            continue
        text = str(chunk.get("chunk_text", "")).strip()
        if len(text) < 120 or len(text) > 1600:
            continue
        key: tuple[str, int] | str = (
            (str(chunk["document_id"]), int(chunk["page_number"]))
            if distinct_pages
            else str(chunk["chunk_id"])
        )
        current = by_page.get(key)
        if current is None or abs(len(text) - 600) < abs(
            len(str(current["chunk_text"])) - 600
        ):
            by_page[key] = chunk
    candidates = list(by_page.values())
    random.Random(seed).shuffle(candidates)
    if len(candidates) < count:
        raise ValueError(
            f"Need {count} unique-page chunks for {filename_marker}; found "
            f"{len(candidates)}"
        )
    return candidates[:count]


def _source_document(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        key: chunk[key]
        for key in ("document_id", "source_filename", "relative_path", "page_number")
    }


def _save_generation_cache(cache_path: Path, cache: dict[str, dict[str, str]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_suffix(".tmp")
    temporary_path.write_text(
        "".join(
            json.dumps({"key": key, **cache[key]}, ensure_ascii=False) + "\n"
            for key in sorted(cache)
        ),
        encoding="utf-8",
    )
    temporary_path.replace(cache_path)


def _load_generation_cache(cache_path: Path) -> dict[str, dict[str, str]]:
    if not cache_path.is_file():
        return {}
    cache: dict[str, dict[str, str]] = {}
    for row in _read_jsonl(cache_path):
        key = row.pop("key", None)
        if not isinstance(key, str):
            raise ValueError(f"Invalid candidate-generation cache entry: {cache_path}")
        cache[key] = {str(name): str(value) for name, value in row.items()}
    return cache


def _cache_chunk_candidates(
    chunks: list[dict[str, Any]],
    category: str,
    cache: dict[str, dict[str, str]],
    cache_path: Path,
    response_schema: dict[str, Any],
    make_prompt: Callable[[list[dict[str, Any]]], str],
) -> None:
    pending = chunks
    for attempt in range(3):
        if not pending:
            return
        items = _ollama_json(make_prompt(pending), response_schema)["items"]
        pending_ids = {str(chunk["chunk_id"]) for chunk in pending}
        grouped_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            if not isinstance(item, dict):
                continue
            chunk_id = str(item.get("chunk_id", ""))
            if chunk_id in pending_ids:
                grouped_items[chunk_id].append(item)
        valid_items = {
            chunk_id: matches[0]
            for chunk_id, matches in grouped_items.items()
            if len(matches) == 1
        }
        rejected_count = len(items) - len(valid_items)
        if rejected_count:
            logger.warning(
                "Ignoring %d duplicate, malformed, or unrequested %s candidate items",
                rejected_count,
                category,
            )
        for chunk_id, item in valid_items.items():
            cache[f"{category}|{chunk_id}"] = {
                "question": str(item.get("question", "")),
                "expected_answer": str(item.get("expected_answer", "")),
            }
        _save_generation_cache(cache_path, cache)
        pending = [
            chunk
            for chunk in pending
            if f"{category}|{chunk['chunk_id']}" not in cache
        ]
    if pending:
        missing_ids = [str(chunk["chunk_id"]) for chunk in pending]
        raise ValueError(
            f"Ollama omitted {category} candidates after retries: {missing_ids}"
        )


def _make_record(
    *,
    question_id: str,
    question: str,
    category: str,
    expected_answer: str,
    reference_chunks: list[dict[str, Any]],
    rationale: str,
) -> dict[str, Any]:
    references = list(dict.fromkeys(str(chunk["chunk_id"]) for chunk in reference_chunks))
    sources: list[dict[str, Any]] = []
    seen_sources: set[tuple[str, int]] = set()
    for chunk in reference_chunks:
        source = _source_document(chunk)
        key = (source["document_id"], source["page_number"])
        if key not in seen_sources:
            sources.append(source)
            seen_sources.add(key)
    return {
        "id": question_id,
        "question": question.strip(),
        "category": category,
        "expected_answer": expected_answer.strip(),
        "reference_chunk_ids": references,
        "sufficient_evidence": category == "answerable",
        "annotation_rationale": rationale.strip(),
        "source_documents": sources,
        "annotation_method": "AI-assisted",
        "review_status": "pending",
    }


def _generate_answerable(
    chunks: list[dict[str, Any]],
    cache: dict[str, dict[str, str]],
    cache_path: Path,
) -> list[dict[str, Any]]:
    for offset in range(0, len(chunks), 5):
        batch = [
            chunk
            for chunk in chunks[offset : offset + 5]
            if f"answerable|{chunk['chunk_id']}" not in cache
        ]
        if not batch:
            continue
        previous_questions = [
            value["question"]
            for key, value in cache.items()
            if key.startswith("answerable|")
        ][-12:]
        def make_prompt(pending: list[dict[str, Any]]) -> str:
            return (
                "For each passage, create one question with a concise answer "
                "directly supported by that passage. Copy chunk_id and preserve "
                "order. No rationale. Do not use outside knowledge. Avoid exact "
                "or near-duplicate wording from these earlier questions: "
                f"{json.dumps(previous_questions, ensure_ascii=False)}. JSON only.\n"
                "PASSAGES:\n"
                + json.dumps(
                    [
                        {
                            "chunk_id": chunk["chunk_id"],
                            "source_filename": chunk["source_filename"],
                            "page_number": chunk["page_number"],
                            "text": chunk["chunk_text"],
                        }
                        for chunk in pending
                    ],
                    ensure_ascii=False,
                )
            )

        _cache_chunk_candidates(
            batch, "answerable", cache, cache_path, ANSWERABLE_SCHEMA, make_prompt
        )
        logger.info(
            "Cached %d/%d answerable candidates",
            sum(key.startswith("answerable|") for key in cache),
            len(chunks),
        )
    return [
        _make_record(
            question_id=f"ax55-a-{index:03d}",
            question=cache[f"answerable|{chunk['chunk_id']}"]["question"],
            category="answerable",
            expected_answer=cache[f"answerable|{chunk['chunk_id']}"]["expected_answer"],
            reference_chunks=[chunk],
            rationale=(
                "AI-assisted candidate based on the cited passage; the source "
                "filename's REV1.0.0 is a document revision and does not by "
                "itself establish hardware V1 applicability. Human review must "
                "confirm applicability, complete answer, and label."
            ),
        )
        for index, chunk in enumerate(chunks, start=1)
    ]


def _generate_partial(
    chunks: list[dict[str, Any]],
    cache: dict[str, dict[str, str]],
    cache_path: Path,
) -> list[dict[str, Any]]:
    for offset in range(0, len(chunks), 2):
        batch = [
            chunk
            for chunk in chunks[offset : offset + 2]
            if f"partial|{chunk['chunk_id']}" not in cache
        ]
        if not batch:
            continue
        previous_questions = [
            value["question"]
            for key, value in cache.items()
            if key.startswith("partial|")
        ][-12:]
        def make_prompt(pending: list[dict[str, Any]]) -> str:
            return (
                "Create one partial/ambiguous V1 support question and concise "
                "expected answer per passage. Each passage is from a Quick "
                "Installation Guide explicitly marked REV4.0.0, while this "
                "research target is hardware revision V1. Ask a question for "
                "which the passage contains relevant information but cannot "
                "establish a safe V1-specific complete answer. Expected answers "
                "must only summarize the passage and state that V1 applicability "
                "is not established. Avoid exact or near-duplicate wording from "
                "these earlier questions: "
                f"{json.dumps(previous_questions, ensure_ascii=False)}. Copy "
                "chunk_id, preserve order, no rationale, JSON only.\nPASSAGES:\n"
                + json.dumps(
                    [
                        {
                            "chunk_id": chunk["chunk_id"],
                            "source_filename": chunk["source_filename"],
                            "page_number": chunk["page_number"],
                            "text": chunk["chunk_text"],
                        }
                        for chunk in pending
                    ],
                    ensure_ascii=False,
                )
            )

        _cache_chunk_candidates(
            batch, "partial", cache, cache_path, ANSWERABLE_SCHEMA, make_prompt
        )
        logger.info(
            "Cached %d/%d partial candidates",
            sum(key.startswith("partial|") for key in cache),
            len(chunks),
        )
    return [
        _make_record(
            question_id=f"ax55-p-{index:03d}",
            question=cache[f"partial|{chunk['chunk_id']}"]["question"],
            category="partial",
            expected_answer=cache[f"partial|{chunk['chunk_id']}"]["expected_answer"],
            reference_chunks=[chunk],
            rationale=(
                f"AI-assisted candidate cites a passage from "
                f"{chunk['source_filename']} page {chunk['page_number']}; "
                "that source identifies hardware revision REV4.0.0, not the "
                "target V1 revision. Human review must confirm the question "
                "is genuinely partial against the complete corpus."
            ),
        )
        for index, chunk in enumerate(chunks, start=1)
    ]


def _generate_unanswerable(
    corpus_filenames: list[str],
    cache: dict[str, dict[str, str]],
    cache_path: Path,
) -> list[dict[str, Any]]:
    topics = [
        "the live restoration time for the user's internet provider outage",
        "the exact Wi-Fi throughput currently measured in the user's home",
        "the user's private router admin password",
        "the user's current ISP account username",
        "the current live outage status for the user's street address",
        "the serial number printed on the user's individual router",
        "the exact signal strength at the user's bedroom right now",
        "the user's ISP contract renewal date",
        "the current public IP address assigned to the user's home connection",
        "whether the user's specific ISP has repaired a local fault today",
        "the exact interference level in the user's home",
        "the user's personal Wi-Fi password after they changed it",
        "the remaining warranty period for the user's individual router",
        "the user's current router uptime since their last power outage",
        "the exact Wi-Fi speed on the user's phone at a particular location",
        "the private account PIN assigned by the user's internet provider",
        "whether a technician has visited the user's home today",
        "the user's current data usage with their internet provider",
        "the exact cause of the user's building-wide power failure",
        "the physical condition of the user's individual router cable",
    ]
    candidates: list[dict[str, Any]] = []
    inventory = ", ".join(sorted(set(corpus_filenames)))
    for offset in range(0, len(topics), 2):
        batch = [
            (index, topic)
            for index, topic in enumerate(topics[offset : offset + 2], start=offset)
            if f"unanswerable|{index:03d}" not in cache
        ]
        if not batch:
            continue
        pending_topics = batch
        for attempt in range(3):
            if not pending_topics:
                break
            prompt = (
                "For each missing-information topic, create exactly one natural "
                "customer question. These are candidate unanswerable questions "
                "because they ask for private, individual, location-specific, or "
                "live facts that static product documents cannot establish. Do "
                "not assert any actual password, measurement, status, date, "
                "address, or device-specific value. Return one item per topic. "
                "The corpus document filenames are: "
                f"{inventory}\nTOPICS:\n"
                + json.dumps(
                    [
                        {"topic_id": f"{index:03d}", "topic": topic}
                        for index, topic in pending_topics
                    ],
                    ensure_ascii=False,
                )
            )
            items = _ollama_json(prompt, UNANSWERABLE_SCHEMA)["items"]
            pending_ids = {f"{index:03d}" for index, _ in pending_topics}
            grouped_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for item in items:
                if not isinstance(item, dict):
                    continue
                topic_id = str(item.get("topic_id", ""))
                if topic_id in pending_ids:
                    grouped_items[topic_id].append(item)
            valid_items = {
                topic_id: matches[0]
                for topic_id, matches in grouped_items.items()
                if len(matches) == 1
            }
            rejected_count = len(items) - len(valid_items)
            if rejected_count:
                logger.warning(
                    "Ignoring %d duplicate, malformed, or unrequested "
                    "unanswerable candidate items",
                    rejected_count,
                )
            for index, _topic in pending_topics:
                item = valid_items.get(f"{index:03d}")
                if item is not None:
                    cache[f"unanswerable|{index:03d}"] = {
                        "question": str(item.get("question", "")),
                    }
            _save_generation_cache(cache_path, cache)
            pending_topics = [
                (index, topic)
                for index, topic in pending_topics
                if f"unanswerable|{index:03d}" not in cache
            ]
        if pending_topics:
            raise ValueError(
                "Ollama omitted unanswerable candidates after retries: "
                + ", ".join(f"{index:03d}" for index, _ in pending_topics)
            )
        logger.info(
            "Cached %d/%d unanswerable candidates",
            sum(key.startswith("unanswerable|") for key in cache),
            len(topics),
        )
    for index, topic in enumerate(topics):
        item = cache[f"unanswerable|{index:03d}"]
        candidates.append(
            _make_record(
                question_id=f"ax55-u-{index + 1:03d}",
                question=str(item.get("question", "")),
                category="unanswerable",
                expected_answer=(
                    "The available static documentation cannot determine "
                    f"{topic}; this requires user-specific or live information."
                ),
                reference_chunks=[],
                rationale=(
                    "AI-assisted candidate asks for private, individual, "
                    "location-specific, or live information absent from "
                    "static product documentation; human review must confirm "
                    "no supporting corpus passage exists."
                ),
            )
        )
    logger.info("Prepared %d/%d unanswerable candidates", len(candidates), len(topics))
    return candidates


def _normalize_question(question: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()


def _validate_candidate_set(
    records: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    pages: list[dict[str, Any]],
) -> dict[str, Any]:
    chunk_map = {str(chunk["chunk_id"]): chunk for chunk in chunks}
    page_map = {
        (str(page["document_id"]), int(page["page_number"])): page
        for page in pages
    }
    for chunk in chunks:
        page_key = (str(chunk["document_id"]), int(chunk["page_number"]))
        page = page_map.get(page_key)
        if page is None:
            raise ValueError(f"Chunk has no page record: {chunk['chunk_id']}")
        for field in ("source_filename", "relative_path", "document_group"):
            if chunk.get(field) != page.get(field):
                raise ValueError(
                    f"Chunk/page provenance mismatch for {chunk['chunk_id']}: {field}"
                )
    ids: set[str] = set()
    question_counts = Counter(
        _normalize_question(str(record["question"])) for record in records
    )
    checks: list[dict[str, Any]] = []
    for record in records:
        if not record["question"].strip() or not record["expected_answer"].strip():
            raise ValueError(f"Empty question or expected answer: {record['id']}")
        if not record["annotation_rationale"].strip():
            raise ValueError(f"Empty annotation rationale: {record['id']}")
        if record["id"] in ids:
            raise ValueError(f"Duplicate question ID: {record['id']}")
        ids.add(record["id"])
        normalized = _normalize_question(record["question"])
        if not normalized:
            raise ValueError(f"Empty question: {record['id']}")
        unknown = set(record["reference_chunk_ids"]) - chunk_map.keys()
        if unknown:
            raise ValueError(
                f"{record['id']} references unknown chunks: {sorted(unknown)}"
            )
        if record["category"] == "answerable" and not record["reference_chunk_ids"]:
            raise ValueError(f"Answerable question has no reference: {record['id']}")
        if record["category"] == "unanswerable" and record["reference_chunk_ids"]:
            raise ValueError(f"Unanswerable question cites evidence: {record['id']}")
        if record["sufficient_evidence"] != (record["category"] == "answerable"):
            raise ValueError(f"Invalid sufficiency label: {record['id']}")
        source_text = " ".join(
            chunk_map[chunk_id]["chunk_text"]
            for chunk_id in record["reference_chunk_ids"]
        ).lower()
        answer_terms = {
            term
            for term in re.findall(r"[a-z0-9]{4,}", record["expected_answer"].lower())
            if term
            not in {
                "with", "from", "that", "this", "they", "them", "your",
                "have", "will", "does", "when", "where", "what", "which",
                "only", "some", "their", "there", "then", "than", "into",
                "also", "should", "would", "could", "cannot", "because",
                "about", "doesn", "isn",
            }
        }
        overlap_terms = answer_terms.intersection(re.findall(r"[a-z0-9]{4,}", source_text))
        overlap_ratio = (
            len(overlap_terms) / len(answer_terms)
            if answer_terms and record["reference_chunk_ids"]
            else None
        )
        source_metadata_matches = all(
            _source_document(chunk_map[chunk_id]) in record["source_documents"]
            for chunk_id in record["reference_chunk_ids"]
        )
        if not source_metadata_matches:
            raise ValueError(f"Source metadata mismatch for {record['id']}")
        checks.append(
            {
                "question_id": record["id"],
                "duplicate_question_review": (
                    "duplicate_requires_human_review"
                    if question_counts[normalized] > 1
                    else "no_exact_duplicate_detected"
                ),
                "reference_chunk_ids_exist": True,
                "source_metadata_matches_chunks": source_metadata_matches,
                "expected_answer_lexical_overlap": (
                    round(overlap_ratio, 3) if overlap_ratio is not None else None
                ),
                "expected_answer_lexical_check": (
                    "corpus_absence_requires_human_review"
                    if not record["reference_chunk_ids"]
                    else "review"
                    if overlap_ratio is None or overlap_ratio < 0.25
                    else "candidate_support_found"
                ),
                "review_status": "pending",
                "automated_text_support_check": (
                    "not a substitute for source review; inspect expected answer "
                    "against cited passage"
                ),
            }
        )
    counts = Counter(record["category"] for record in records)
    if dict(counts) != TARGET_COUNTS:
        raise ValueError(f"Candidate category counts are {dict(counts)}, not target")
    return {"chunk_map": chunk_map, "checks": checks}


def _assert_no_near_duplicates(
    validation: list[dict[str, Any]], test: list[dict[str, Any]]
) -> None:
    for valid_record in validation:
        first = _normalize_question(valid_record["question"])
        for test_record in test:
            second = _normalize_question(test_record["question"])
            similarity = SequenceMatcher(None, first, second).ratio()
            if similarity >= 0.88:
                raise ValueError(
                    "Near-duplicate question across splits: "
                    f"{valid_record['id']} / {test_record['id']} "
                    f"(similarity={similarity:.3f})"
                )


def _stratified_split(
    records: list[dict[str, Any]], seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for first_index, first in enumerate(records):
        first_question = _normalize_question(first["question"])
        for second_index in range(first_index + 1, len(records)):
            second_question = _normalize_question(records[second_index]["question"])
            if SequenceMatcher(None, first_question, second_question).ratio() >= 0.88:
                first_root = find(first_index)
                second_root = find(second_index)
                if first_root != second_root:
                    parent[first_root] = second_root

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[find(index)].append(record)
    groups = list(grouped.values())
    random.Random(seed).shuffle(groups)

    target = tuple(VALIDATION_COUNTS[category] for category in CATEGORIES)
    states: dict[tuple[int, ...], list[int]] = {(0, 0, 0): []}
    for group_index, group in enumerate(groups):
        counts = Counter(record["category"] for record in group)
        vector = tuple(counts.get(category, 0) for category in CATEGORIES)
        for state, selected_groups in list(states.items()):
            combined = tuple(
                state[index] + vector[index]
                for index in range(len(CATEGORIES))
            )
            if all(combined[index] <= target[index] for index in range(len(target))):
                states.setdefault(combined, [*selected_groups, group_index])
    selected = states.get(target)
    if selected is None:
        raise ValueError(
            "Cannot create the requested stratified split without placing "
            "near-duplicate questions in different sets"
        )

    validation_group_ids = set(selected)
    validation = [
        record
        for index, group in enumerate(groups)
        if index in validation_group_ids
        for record in group
    ]
    test = [
        record
        for index, group in enumerate(groups)
        if index not in validation_group_ids
        for record in group
    ]
    rng = random.Random(seed)
    rng.shuffle(validation)
    rng.shuffle(test)
    return validation, test


def build_dataset(root: Path, *, seed: int = SEED, overwrite: bool = False) -> dict[str, Any]:
    """Generate, validate, and stratify AI-assisted candidates."""
    data_dir = root / "data" / "evaluation"
    outputs = (
        data_dir / "candidate_questions.jsonl",
        data_dir / "validation.jsonl",
        data_dir / "test.jsonl",
        data_dir / "annotation_review.jsonl",
        data_dir / "split_assignments.csv",
    )
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Evaluation output already exists; preserve it or rerun with --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    chunks = _read_jsonl(root / "data" / "processed" / "chunks.jsonl")
    pages = _read_jsonl(root / "data" / "processed" / "pages.jsonl")
    cache_path = data_dir / ".generation_cache.jsonl"
    cache = _load_generation_cache(cache_path)
    product_chunks = _unique_page_chunks(
        chunks,
        filename_marker="Archer",
        required_marker="UG_REV1.0.0",
        count=60,
        seed=seed,
    )
    revision_four_chunks = _unique_page_chunks(
        chunks,
        filename_marker="Archer AX55",
        required_marker="QIG_REV4.0.0",
        count=20,
        seed=seed + 1,
        distinct_pages=False,
    )
    filenames = sorted({str(chunk["source_filename"]) for chunk in chunks})

    records = (
        _generate_answerable(product_chunks, cache, cache_path)
        + _generate_unanswerable(filenames, cache, cache_path)
        + _generate_partial(revision_four_chunks, cache, cache_path)
    )
    validation, test = _stratified_split(records, seed)
    _assert_no_near_duplicates(validation, test)

    audit = _validate_candidate_set(records, chunks, pages)
    split_by_id = {
        record["id"]: "validation" for record in validation
    } | {record["id"]: "test" for record in test}
    data_dir.mkdir(parents=True, exist_ok=True)

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        temporary_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        temporary_path.replace(path)

    write_jsonl(outputs[0], records)
    write_jsonl(outputs[1], validation)
    write_jsonl(outputs[2], test)
    review_rows = []
    for record, check in zip(records, audit["checks"], strict=True):
        review_rows.append(
            {
                "record": record,
                "split": split_by_id[record["id"]],
                "automated_checks": check,
                "required_human_review": [
                    "verify question and expected answer against original source pages",
                    "verify reference chunk IDs and page provenance",
                    "verify revision and region applicability",
                    "do not infer hardware V1 from the User Guide document revision REV1.0.0",
                    "confirm category and sufficient_evidence label",
                    "check duplicate or ambiguous wording",
                ],
                "review_status": "pending",
                "reviewer": None,
                "review_notes": "",
            }
        )
    write_jsonl(outputs[3], review_rows)
    assignments_temporary = outputs[4].with_suffix(outputs[4].suffix + ".tmp")
    with assignments_temporary.open("w", newline="", encoding="utf-8") as assignments_file:
        writer = csv.DictWriter(
            assignments_file, fieldnames=["question_id", "category", "split", "seed"]
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "question_id": record["id"],
                    "category": record["category"],
                    "split": split_by_id[record["id"]],
                    "seed": seed,
                }
            )
    assignments_temporary.replace(outputs[4])

    return {
        "count": len(records),
        "category_counts": dict(Counter(record["category"] for record in records)),
        "validation_counts": dict(Counter(record["category"] for record in validation)),
        "test_counts": dict(Counter(record["category"] for record in test)),
        "seed": seed,
        "review_status": "pending",
        "records": records,
        "validation": validation,
        "test": test,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    result = build_dataset(settings.project_root, seed=args.seed, overwrite=args.overwrite)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key not in {"records", "validation", "test"}},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
