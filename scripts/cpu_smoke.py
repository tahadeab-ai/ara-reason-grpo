"""Exercise Arabic answer scoring and shard selection on synthetic rows.

From the repository root, run: python -B -S -m scripts.cpu_smoke
Requires Python 3.10+ and uses only the standard library.
"""

import json
import unittest

from src.resumable_eval import evaluate_row_record, filter_shard_and_pending


class EvaluationSmokeTest(unittest.TestCase):
    def test_scores_synthetic_arabic_answers(self) -> None:
        row = {"problem_id": "example-1", "question": "كم يساوي ٢ + ٢؟", "ground_truth": "4"}
        reasoning = "<think>نجمع اثنين مع اثنين فنحصل على أربعة.</think>"

        for answer, expected_number, expected_correct in (("٤", 4, True), ("٥", 5, False)):
            with self.subTest(answer=answer):
                completion = f"{reasoning}<answer>{answer}</answer>"
                record = evaluate_row_record(row, completion)
                restored = json.loads(json.dumps(record, ensure_ascii=False))

                self.assertEqual(restored["problem_id"], row["problem_id"])
                self.assertEqual(restored["completion"], completion)
                self.assertEqual(restored["extracted_answer"], expected_number)
                self.assertIs(restored["correct"], expected_correct)
                self.assertIs(restored["format_valid"], True)

    def test_skips_completed_rows_on_their_original_shard(self) -> None:
        rows = [{"problem_id": f"example-{number}"} for number in range(4)]
        completed_ids = {"example-0"}

        self.assertEqual(filter_shard_and_pending(rows, 0, 2, completed_ids), [rows[2]])
        self.assertEqual(filter_shard_and_pending(rows, 1, 2, completed_ids), [rows[1], rows[3]])


if __name__ == "__main__":
    unittest.main()
