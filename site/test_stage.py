"""Focused publication guards; these fixtures test schema, not research outcomes."""
import copy
import tempfile
import unittest
from pathlib import Path
from stage import validate_experiment_details


class ExperimentDetailsTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.link = "researches/Q1/e1/README.md"
        p = self.root / self.link
        p.parent.mkdir(parents=True)
        p.write_text("schema fixture")
        detail = {k: {"en": "Description", "zh": "说明"} for k in
                  ("question", "comparison", "criteria", "conclusion")}
        detail["evidence"] = self.link
        self.row = {"id": "e1", "link": self.link, "details": detail}
        self.manifest = {"questions": [{"id": "Q1", "experiments": [self.row]}]}

    def test_valid(self):
        self.assertEqual(validate_experiment_details(self.manifest, self.root), 1)

    def test_missing_field(self):
        del self.row["details"]["criteria"]
        with self.assertRaisesRegex(ValueError, "detail fields"):
            validate_experiment_details(self.manifest, self.root)

    def test_missing_language(self):
        self.row["details"]["conclusion"]["zh"] = " "
        with self.assertRaisesRegex(ValueError, "bilingual conclusion"):
            validate_experiment_details(self.manifest, self.root)

    def test_wrong_evidence(self):
        self.row["details"]["evidence"] = "researches/Q1/e2/README.md"
        with self.assertRaisesRegex(ValueError, "differs"):
            validate_experiment_details(self.manifest, self.root)

    def test_missing_evidence_file(self):
        (self.root / self.link).unlink()
        with self.assertRaisesRegex(ValueError, "Unavailable"):
            validate_experiment_details(self.manifest, self.root)

    def test_duplicate(self):
        self.manifest["questions"][0]["experiments"].append(copy.deepcopy(self.row))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_experiment_details(self.manifest, self.root)


if __name__ == "__main__":
    unittest.main()
