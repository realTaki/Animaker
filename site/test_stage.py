"""Focused publication guards; these fixtures test schema, not research outcomes."""
import copy
import tempfile
import unittest
from pathlib import Path
from stage import validate_experiment_details, validate_figure_context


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


class FigureContextTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.rel = "assets/example.webp"
        p = self.root / self.rel
        p.parent.mkdir(parents=True)
        p.write_bytes(b"schema fixture")
        self.figure = {"id": "example", "qid": "Q1/e1",
                       "title": {"en": "Evidence", "zh": "依据"},
                       "caption": {"en": "Description", "zh": "说明"}}
        self.manifest = {"questions": [{"id": "Q1", "experiments": [{"id": "e1"}]}],
                         "figures": [self.figure]}

    def test_mapped(self):
        self.assertEqual(validate_figure_context(self.manifest, self.root, {self.rel}), 1)

    def test_orphan(self):
        self.figure["qid"] = "Q1/e2"
        with self.assertRaisesRegex(ValueError, "Orphan"):
            validate_figure_context(self.manifest, self.root, {self.rel})

    def test_duplicate(self):
        self.manifest["figures"].append(copy.deepcopy(self.figure))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_figure_context(self.manifest, self.root, {self.rel})

    def test_missing_allowlist(self):
        with self.assertRaisesRegex(ValueError, "Unavailable"):
            validate_figure_context(self.manifest, self.root, set())

    def test_missing_caption_language(self):
        del self.figure["caption"]["zh"]
        with self.assertRaisesRegex(ValueError, "bilingual figure caption"):
            validate_figure_context(self.manifest, self.root, {self.rel})


if __name__ == "__main__":
    unittest.main()
