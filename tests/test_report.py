import json
import tempfile
import unittest
from pathlib import Path

from tinylab.eval import collect, format_table


class ReportTests(unittest.TestCase):
    def test_collect_ignores_non_eval_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "base").mkdir()
            (root / "base" / "result.json").write_text(
                json.dumps({"kind": "eval", "name": "base", "method": "baseline",
                            "mean_score": 0.5, "exact_match_rate": 0.1,
                            "prompt_count": 4}),
                encoding="utf-8",
            )
            (root / "alt").mkdir()
            (root / "alt" / "result.json").write_text(
                json.dumps({"kind": "train", "name": "alt"}), encoding="utf-8"
            )
            results = collect(root)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["method"], "baseline")
            self.assertIn("baseline", format_table(results))
