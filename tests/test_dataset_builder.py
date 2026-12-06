import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.dataset_builder import (
    _cache_chunk_candidates,
    _generate_unanswerable,
    _load_generation_cache,
    _stratified_split,
)


class DatasetBuilderTests(unittest.TestCase):
    def test_partial_model_batch_retries_only_missing_chunk_ids(self) -> None:
        chunks = [
            {"chunk_id": "chunk-1"},
            {"chunk_id": "chunk-2"},
        ]
        responses = [
            {
                "items": [
                    {
                        "chunk_id": "chunk-1",
                        "question": "Question one?",
                        "expected_answer": "Answer one.",
                    },
                    {
                        "chunk_id": "not-requested",
                        "question": "Untrusted question?",
                        "expected_answer": "Untrusted answer.",
                    },
                ]
            },
            {
                "items": [
                    {
                        "chunk_id": "chunk-2",
                        "question": "Question two?",
                        "expected_answer": "Answer two.",
                    }
                ]
            },
        ]
        prompts: list[str] = []

        def make_prompt(pending: list[dict[str, str]]) -> str:
            prompt = ",".join(chunk["chunk_id"] for chunk in pending)
            prompts.append(prompt)
            return prompt

        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "generation-cache.jsonl"
            cache: dict[str, dict[str, str]] = {}
            with patch(
                "evaluation.dataset_builder._ollama_json",
                side_effect=responses,
            ) as ollama_json:
                _cache_chunk_candidates(
                    chunks,
                    "answerable",
                    cache,
                    cache_path,
                    {},
                    make_prompt,
                )
            saved_cache = _load_generation_cache(cache_path)

        self.assertEqual(ollama_json.call_count, 2)
        self.assertEqual(prompts, ["chunk-1,chunk-2", "chunk-2"])
        self.assertEqual(set(cache), {"answerable|chunk-1", "answerable|chunk-2"})
        self.assertEqual(len(saved_cache), 2)

    def test_still_missing_candidates_raise_after_bounded_retries(self) -> None:
        chunks = [{"chunk_id": "chunk-1"}, {"chunk_id": "chunk-2"}]
        response = {
            "items": [
                {
                    "chunk_id": "chunk-1",
                    "question": "Question one?",
                    "expected_answer": "Answer one.",
                }
            ]
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "generation-cache.jsonl"
            cache: dict[str, dict[str, str]] = {}
            with patch(
                "evaluation.dataset_builder._ollama_json",
                side_effect=[response, {"items": []}, {"items": []}],
            ) as ollama_json:
                with self.assertRaisesRegex(
                    ValueError, "Ollama omitted answerable candidates after retries"
                ):
                    _cache_chunk_candidates(
                        chunks,
                        "answerable",
                        cache,
                        cache_path,
                        {},
                        lambda pending: ",".join(
                            chunk["chunk_id"] for chunk in pending
                        ),
                    )

        self.assertEqual(ollama_json.call_count, 3)
        self.assertIn("answerable|chunk-1", cache)

    def test_unanswerable_generation_resumes_partial_cache(self) -> None:
        cache = {
            f"unanswerable|{index:03d}": {"question": f"Question {index}?"}
            for index in range(19)
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "generation-cache.jsonl"
            with patch(
                "evaluation.dataset_builder._ollama_json",
                return_value={
                    "items": [{"topic_id": "019", "question": "Question 19?"}]
                },
            ) as ollama_json:
                records = _generate_unanswerable(
                    ["guide.pdf"], cache, cache_path
                )

        self.assertEqual(len(records), 20)
        self.assertEqual(records[-1]["question"], "Question 19?")
        ollama_json.assert_called_once()

    def test_near_duplicates_are_grouped_without_changing_stratified_counts(self) -> None:
        category_offsets = {"answerable": 3, "unanswerable": 9, "partial": 17}

        def make_record(category: str, index: int) -> dict[str, str]:
            token = "".join(
                random.Random(
                    f"{category}-{index}-{position + category_offsets[category]}"
                ).choice("abcdefghijklmnopqrstuvwxyz")
                for position in range(10)
            )
            question = (
                "How do I log into the router admin page?"
                if category == "answerable" and index < 2
                else f"{category.title()} support scenario {token}?"
            )
            return {
                "id": f"{category}-{index}",
                "category": category,
                "question": question,
            }

        records = [
            make_record(category, index)
            for category, count in (
                ("answerable", 60),
                ("unanswerable", 20),
                ("partial", 20),
            )
            for index in range(count)
        ]
        validation, test = _stratified_split(records, seed=2026)
        validation_ids = {record["id"] for record in validation}
        test_ids = {record["id"] for record in test}
        self.assertEqual(
            sum(record["category"] == "answerable" for record in validation), 18
        )
        self.assertEqual(
            {
                category: sum(
                    record["category"] == category for record in validation
                )
                for category in ("answerable", "unanswerable", "partial")
            },
            {"answerable": 18, "unanswerable": 6, "partial": 6},
        )
        self.assertEqual(len(validation), 30)
        self.assertEqual(len(test), 70)
        self.assertEqual(
            validation_ids & test_ids,
            set(),
        )
        self.assertEqual(
            ("answerable-0" in validation_ids),
            ("answerable-1" in validation_ids),
        )


if __name__ == "__main__":
    unittest.main()
