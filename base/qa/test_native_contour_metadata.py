"""Regression for the actual Three-Live v2.0.1 asset-resolution failure."""
import importlib.util
import json
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "native_contour_batch",
    Path(__file__).resolve().parents[2] / "tools/qa/native-contour-batch.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

def result(meta):
    return {"content": [{"type": "image", "data": "unused"},
                        {"type": "text", "text": json.dumps(meta)}],
            "isError": False}

class RendererMetadataTest(unittest.TestCase):
    def test_actual_missing_asset_despite_rpc_success(self):
        meta = {"valid": False, "resolvedAssets": [],
                "assetDiagnostics": [{"code": "ASSET_MISSING", "id": "willow-mask",
                  "message": 'Asset "willow-mask" not found (willow-mask.glb).',
                  "nodeName": "Willow original"}]}
        with self.assertRaisesRegex(ValueError, "ASSET_MISSING.*willow-mask"):
            tool.renderer_metadata(result(meta), "00-mask.js")

    def test_actual_resolved_mask_and_separate_broad_validation(self):
        meta = {"valid": True, "assetDiagnostics": [],
                "resolvedAssets": [{"bytes": 171568, "deduped": False,
                  "id": "willow-mask", "nodeName": "Willow original", "triangles": 4000}]}
        self.assertEqual(tool.renderer_metadata(result(meta), "00-mask.js"), meta)
        # An unrelated broad rig validator verdict is reported, while static
        # contour verification is a distinct measured task.
        meta["valid"] = False
        self.assertFalse(tool.renderer_metadata(result(meta), "00-mask.js")["valid"])

    def test_missing_official_metadata(self):
        with self.assertRaisesRegex(ValueError, "Missing renderer metadata"):
            tool.renderer_metadata({"content": []}, "00-mask.js")

if __name__ == "__main__":
    unittest.main()
