"""Model-free checks for receipt preservation and orbit input eligibility."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_ai_sheet_audit as runner


class ReceiptTests(unittest.TestCase):
    def test_existing_receipt_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "receipt.json"
            output.write_text("frozen")
            with patch.object(sys, "argv", ["runner", "--output", str(output)]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    runner.main()
            self.assertEqual(output.read_text(), "frozen")

    def test_partial_or_unreliable_sheet_is_ineligible(self):
        cases = [("partial", "quarter_arc_0_90", "VALID"),
                 ("unreliable", "360deg_8view", "ABSTAIN_MASK_UNRELIABLE"),
                 ("complete", "360deg_8view", "VALID")]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "receipt.json"
            (Path(tmp) / "sheet.png").write_bytes(b"fixture")
            entries = [(name, "sheet.png", kind) for name, kind, _ in cases]
            results = [dict(audit_status=status, conflicts=[1],
                            orbit_map_gain=0., inlier_lovo_iou_nominal=0.,
                            inlier_lovo_iou_refined=0., runtime_sec=0.)
                       for _, _, status in cases]
            with patch.object(sys, "argv", ["runner", "--output", str(output)]), \
                 patch.object(runner, "REPO", tmp), patch.object(runner, "PUBLIC_SHEETS", entries), \
                 patch.object(runner.cv2, "imread"), patch.object(runner.cv2, "cvtColor"), \
                 patch.object(runner.ca, "extract_panels_2x4"), \
                 patch.object(runner.ca, "audit_eight_view_sheet", side_effect=results), \
                 contextlib.redirect_stdout(io.StringIO()):
                runner.main()
            receipt = json.loads(output.read_text())
            self.assertEqual([r["eligible_for_orbit_estimates"] for r in receipt.values()],
                             [False, False, True])
            self.assertEqual(receipt["partial"]["audit_status"], "VALID")
            self.assertEqual(receipt["unreliable"]["conflicts"], [1])


if __name__ == "__main__":
    unittest.main()
