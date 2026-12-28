"""Focused publication guards; these fixtures test schema, not research outcomes."""
import copy
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from stage import validate_experiment_details, validate_figure_context, validate_featured_roles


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


class FeaturedRoleTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.site = self.root / "site"
        (self.site / "assets").mkdir(parents=True)
        self.paths = set()
        self.manifest = {"roles": []}
        self.receipt = {"roles": {}}
        self.native = {"parts":1, "triangles":1, "skinJoints":1, "clips":1}
        obj = {"asset":{"version":"2.0"},"nodes":[{"mesh":0,"skin":0},{"name":"Fixture joint"}],"scenes":[{"nodes":[0,1]}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"accessors":[{"count":3}],"skins":[{"joints":[1]}],"animations":[{}]}
        payload = json.dumps(obj).encode()
        payload += b" " * ((-len(payload)) % 4)
        self.glb = struct.pack("<4sII",b"glTF",2,len(payload)+20) + struct.pack("<I4s",len(payload),b"JSON") + payload
        model = hashlib.sha256(self.glb).hexdigest()
        for rid in ("pilot", "manju", "willow"):
            task = f"tasks/{rid}/README.md"
            rfile = self.root / task
            rfile.parent.mkdir(parents=True)
            rfile.write_text("fixture")
            model_source = f"tasks/{rid}/selected.glb"
            (self.root / model_source).write_bytes(self.glb)
            imgpaths = {k:f"assets/{rid}-{k}.webp" for k in ("reference","preview","hero")}
            digests = {}
            for key, rel in imgpaths.items():
                f = self.site / rel
                f.write_bytes(rel.encode())
                self.paths.add(rel)
                digests[key+"SHA256"] = hashlib.sha256(f.read_bytes()).hexdigest()
            public = f"models/{rid}.glb"
            self.paths.add(public)
            featured = {"from":"complete","revision":"fixture","statusLabel":{"en":"Study","zh":"研究"},
                        **imgpaths,"sourceModelSHA256":model,"recordPath":task,"modelSource":model_source,
                        "publicModel":public,"bytes":len(self.glb),"native":self.native}
            self.manifest["roles"].append({"id":rid,"links":task,
                "snapshot":{"glbSHA256":model,"sourceReceipt":task},"featured":featured})
            self.receipt["roles"][rid] = {"selectedFrom":"complete","modelSHA256":model,"recordPath":task,
                "native":self.native,"bytes":len(self.glb),**digests}
        self.one = self.manifest["roles"][0]["featured"]

    def validate(self):
        return validate_featured_roles(self.manifest,self.site,self.root,self.paths,self.receipt)

    def test_three_exact_featured(self):
        self.assertEqual(len(self.validate()),3)

    def test_disallowed_model_path(self):
        self.one["publicModel"]="models/other.glb"
        with self.assertRaisesRegex(ValueError,"featured GLB"):
            self.validate()

    def test_selected_identity(self):
        self.one["sourceModelSHA256"]="b"*64
        with self.assertRaisesRegex(ValueError,"identity mismatch"):
            self.validate()

    def test_actual_bytes(self):
        (self.site / self.one["hero"]).write_bytes(b"wrong bytes")
        with self.assertRaisesRegex(ValueError,"mismatched featured asset"):
            self.validate()

    def test_model_bytes(self):
        (self.root / self.one["modelSource"]).write_bytes(b"wrong bytes")
        with self.assertRaisesRegex(ValueError,"mismatched featured GLB"):
            self.validate()

    def test_native_roster(self):
        self.one["native"]={**self.native,"triangles":99}
        self.receipt["roles"]["pilot"]["native"]=self.one["native"]
        with self.assertRaisesRegex(ValueError,"native roster mismatch"):
            self.validate()

    def test_task_link(self):
        (self.root / self.one["recordPath"]).unlink()
        with self.assertRaisesRegex(ValueError,"Unavailable featured role record"):
            self.validate()

    def test_qualified_research_role(self):
        role=self.manifest["roles"][0]
        role["researchStates"]=[{"id":"rebuild","evidencePath":self.one["recordPath"],"provenance":{"glbSHA256":self.one["sourceModelSHA256"]}}]
        self.one["from"]="rebuild"
        self.receipt["roles"]["pilot"]["selectedFrom"]="rebuild"
        self.assertEqual(len(self.validate()),3)


if __name__ == "__main__":
    unittest.main()
