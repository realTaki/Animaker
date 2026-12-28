"""Regression tests for replay bookkeeping. No model data or fit is created."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from verify_replay import verify


class VerifyReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.archive = json.loads(
            (Path(__file__).parent / "receipts/aggregate-results.json").read_text()
        )
        self.name = "correspondence"
        self.path = self.work / "code/keqing/q3-correspondence-real-v1/evaluation/receipt.json"
        self.path.parent.mkdir(parents=True)
        self.ref = self.archive[self.name]

    def make_result(self, data):
        self.path.write_text(json.dumps(data))
        return self.record(
            hashlib.sha256(self.path.read_bytes()).hexdigest()
        )

    def record(self, digest):
        return {
            self.name: {
                "replayResultSHA256": digest,
                "historicalResultSHA256": self.ref["resultSHA256"],
                "gate": self.ref["gate"],
            }
        }

    def declare(self, record):
        (self.work / "replay-receipt.json").write_text(json.dumps(record))

    def result(self):
        # Only verifier structure/receipt values from the existing measured aggregate.
        # This test does not generate an observation or report scientific performance.
        return {"gate": self.ref["gate"], "methods": self.ref["methods"]}

    def test_missing_and_empty_receipt(self):
        with self.assertRaisesRegex(ValueError, "receipt"):
            verify(self.work)
        self.declare({})
        with self.assertRaisesRegex(ValueError, "nonempty"):
            verify(self.work)

    def test_declared_missing_result(self):
        self.declare(self.record("0" * 64))
        with self.assertRaisesRegex(ValueError, "missing"):
            verify(self.work)

    def test_wrong_result_hash(self):
        record = self.make_result(self.result())
        record[self.name]["replayResultSHA256"] = "0" * 64
        self.declare(record)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            verify(self.work)

    def test_truncated_methods(self):
        result = self.result()
        result["methods"] = result["methods"][:1]
        self.declare(self.make_result(result))
        with self.assertRaisesRegex(ValueError, "method count mismatch"):
            verify(self.work)

    def test_two_pendant_exact_measured_result_and_wrong_outcome(self):
        self.name = "two-pendant"
        self.path = self.work / "code/ayaka/q3-two-side-locks-real-feasibility-v1/evaluation/receipt.json"
        self.path.parent.mkdir(parents=True)
        self.ref = self.archive[self.name]
        result = {k: self.ref[k] for k in ("sourceScope", "sourceTopology", "sourceClearance", "sourceStats", "results", "gate")}
        result["numericPass"] = self.ref["strictPass"]
        self.declare(self.make_result(result))
        self.assertEqual(set(verify(self.work)), {"two-pendant"})
        result["numericPass"] = True
        self.declare(self.make_result(result))
        with self.assertRaisesRegex(ValueError, "strict outcome"):
            verify(self.work)

    def test_valid_subset_and_undeclared_file(self):
        self.declare(self.make_result(self.result()))
        self.assertEqual(set(verify(self.work)), {self.name})
        other = self.work / "code/keqing/q3-cluster-real-v1/evaluation/result.json"
        other.parent.mkdir(parents=True)
        other.write_text("{}")
        with self.assertRaisesRegex(ValueError, "undeclared"):
            verify(self.work)


if __name__ == "__main__":
    unittest.main()
