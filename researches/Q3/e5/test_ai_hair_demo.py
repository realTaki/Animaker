"""Model-free camera handoff, offset, split, abstention, primitive geometry, and replay-verifier tests."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import compositional_hair as ch
import run_ai_hair_demo as demo
import verify_replay as vr

HERE = Path(__file__).resolve().parent


class CameraHandoffAndPrimitiveTests(unittest.TestCase):
    def setUp(self):
        self.masks = []
        for i in range(8):
            m = np.zeros((demo.SIZE, demo.SIZE), dtype=bool)
            m[20 + i:40 + i, 30:50] = True
            self.masks.append(m)
        self.audit = {
            "audit_status": "VALID",
            "inliers": [0, 1, 2, 3, 4, 6],
            "conflicts": [5, 7],
            "per_view": [
                {"panel": i, "status": "CONFLICT" if i in (5, 7) else "INLIER",
                 "nominal_yaw": i * 45.0, "estimated_yaw": i * 45.0 + 2.0, "estimated_dx": 3.0}
                for i in reversed(range(8))
            ],
        }

    def test_actual_schema_and_offset_sign(self):
        plan = demo.prepare_comparison(self.masks, self.audit)
        self.assertEqual(plan["estimated_yaws"], [2., 47., 92., 137., -178., -133., -88., -43.])
        self.assertEqual(plan["estimated_dx_128"], [4] * 8)
        self.assertEqual(plan["clean_fit_panels"], (0, 1, 2, 4))
        m = plan["corrected_masks"][0]
        self.assertTrue(m[20:40, 26:46].all())
        self.assertEqual(m.sum(), 400)
        self.assertFalse(m[:, 46:].any())

    def test_split_and_six_arm_matched_comparison(self):
        fit_calls = []
        def fake_fit(masks, yaws, target, scale, **kw):
            fit_calls.append((kw["arm"], len(masks), yaws))
            return dict(tris_xyz=np.array([len(fit_calls)]), n_tris=1200,
                        n_active_masses=1 if kw["arm"] == "arm4_multi_primitive" else 0,
                        n_active_locks=2, n_controls=30, eval_calls=10, runtime_sec=0.1)
        def fake_render(tris, target, scale, yaw, elev, **kw):
            i = 3 if yaw in (135., 137.) else 6
            m = self.masks[i]
            return demo.ca.shift_x_2d(m, -4) if yaw in (137., -88.) else m
        res = demo.compare(self.masks, self.audit, fit=fake_fit, render=fake_render)
        self.assertEqual(len(res["arms"]), 6)
        self.assertEqual([a["training_panels"] for a in res["arms"].values()],
                         [[0, 1, 2, 4, 5, 7], [0, 1, 2, 4], [0, 1, 2, 4]] * 2)
        self.assertTrue(all(a[g]["mean_iou"] == 1.0 for a in res["arms"].values()
                            for g in ("held_nominal_gauge", "held_estimated_gauge")))

    def test_invalid_audit_abstains(self):
        for status in ("ABSTAIN_MASK_UNRELIABLE", None):
            self.audit["audit_status"] = status
            with self.assertRaises(demo.Abstain):
                demo.compare(self.masks, self.audit,
                             fit=lambda *a, **kw: self.fail("Abstention should never fit"))

    def test_volumetric_mass_mesh_topology_and_outward_normals(self):
        env = {"center": np.zeros(3), "H_est": 1.0}
        tris = ch.build_editable_volumetric_mass(env, np.array([0.1, 0.2, 0.3, 0.12, 0.10, 0.14, 0.2, -0.1, 0.15]))
        self.assertEqual(len(tris), 80)
        self.assertTrue(np.all(np.isfinite(tris)))
        ctr = np.array([0.1, 0.2, 0.3])
        nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        dots = np.sum(nrm * (tris.mean(axis=1) - ctr[None, :]), axis=1)
        self.assertTrue(np.all(dots > 0.0), "All volumetric mass faces must be outward-facing")

    def test_grouped_obj_export_contains_semantic_groups(self):
        env = {"center": np.zeros(3), "H_est": 1.0, "z_bot": -0.5, "z_top": 0.5,
               "z_lin": np.linspace(-0.5, 0.5, 10), "phi_lin": np.linspace(-np.pi, np.pi, 12, endpoint=False),
               "r_outer_filled": np.full((10, 12), 0.3)}
        m_tr = ch.build_editable_volumetric_mass(env, np.array([0., 0., 0.3, 0.1, 0.1, 0.1, 0., 0., 0.]))
        l_tr = ch.build_editable_lock_ribbon(env, np.array([0., 0.8, 0.3, 0., 0.02, 0.1, 0.01]))
        fake_res = {"parts_tris": {"cranial_shell": m_tr, "nape_inner_lining": np.zeros((0, 3, 3)),
                                   "masses": [m_tr], "locks": [l_tr]}}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.obj"
            ch.export_grouped_obj(fake_res, str(p))
            txt = p.read_text()
            self.assertIn("g cranial_shell", txt)
            self.assertIn("g hair_mass_01", txt)
            self.assertIn("g hair_lock_01", txt)


class ReplayVerifierTests(unittest.TestCase):
    def test_ai_replay_verifier_ignores_timings_and_catches_drift(self):
        frozen = json.loads((HERE / "corrected-sheet-receipt.json").read_text())
        live = copy.deepcopy(frozen)
        live["sheets"]["manju_head_hair"]["arms"]["arm4_clean_camera_estimates"]["runtime_sec"] += 99.5
        res = vr.verify_ai_replay(live, frozen, check_disk_hashes=True, atol=1e-12)
        self.assertEqual(res["status"], "VERIFIED")
        self.assertEqual(res["max_abs_diff"], 0.0)
        self.assertGreater(res["checked_floats"], 100)

        # Metric drift must fail
        drifted = copy.deepcopy(frozen)
        drifted["sheets"]["pilot_head_hair"]["arms"]["arm4_clean_camera_estimates"]["held_estimated_gauge"]["mean_iou"] += 1e-6
        with self.assertRaises(vr.ReplayMismatchError):
            vr.verify_ai_replay(drifted, frozen, check_disk_hashes=False, atol=1e-12)

        # Camera estimate drift must fail
        cam_drift = copy.deepcopy(frozen)
        cam_drift["sheets"]["manju_head_hair"]["estimated_dx_128"][0] += 1
        with self.assertRaises(vr.ReplayMismatchError):
            vr.verify_ai_replay(cam_drift, frozen, check_disk_hashes=False, atol=1e-12)

        # Pinned hash drift must fail
        sha_drift = copy.deepcopy(frozen)
        sha_drift["solver_sha256"] = "0" * 64
        with self.assertRaises(vr.ReplayMismatchError):
            vr.verify_ai_replay(sha_drift, frozen, check_disk_hashes=True, atol=1e-12)

    def test_known_geometry_verifier_ignores_timings_and_catches_drift(self):
        frozen = json.loads((HERE / "actual-summary.json").read_text())
        live = copy.deepcopy(frozen)
        live["total_wall_sec"] = 999.0
        live["ningguang_upper_hair"]["arms"]["arm4_multi_primitive"]["runtime_sec"] = 123.4
        res = vr.verify_known_geometry_replay(live, frozen, check_disk_hashes=True, atol=1e-5)
        self.assertEqual(res["status"], "VERIFIED")
        self.assertEqual(res["max_abs_diff"], 0.0)
        self.assertGreater(res["checked_floats"], 1000)

        drifted = copy.deepcopy(frozen)
        drifted["ningguang_upper_hair"]["arms"]["arm4_multi_primitive"]["surface_3d"]["sym_rms_over_H"] += 0.0005
        with self.assertRaises(vr.ReplayMismatchError):
            vr.verify_known_geometry_replay(drifted, frozen, check_disk_hashes=False, atol=1e-5)


    def test_required_sections_cannot_be_omitted_from_both_receipts(self):
        frozen = json.loads((HERE / "actual-summary.json").read_text())
        minimal = {"solver_sha256": frozen["solver_sha256"]}
        with self.assertRaises(vr.ReplayMismatchError):
            vr.verify_known_geometry_replay(minimal, minimal)
        partial = copy.deepcopy(frozen)
        del partial["ningguang_upper_hair"]["arms"]["arm4_multi_primitive"]["held11_640"]
        with self.assertRaises(vr.ReplayMismatchError):
            vr.verify_known_geometry_replay(partial, partial, check_disk_hashes=False)
        ai = json.loads((HERE / "corrected-sheet-receipt.json").read_text())
        partial_ai = copy.deepcopy(ai)
        partial_ai["sheets"]["manju_head_hair"]["arms"] = {}
        with self.assertRaises(vr.ReplayMismatchError):
            vr.verify_ai_replay(partial_ai, partial_ai, check_disk_hashes=False)

    def test_integer_counts_and_tolerances_fail_closed(self):
        frozen = json.loads((HERE / "actual-summary.json").read_text())
        drift = copy.deepcopy(frozen)
        drift["lumine_hair_cap"]["arms"]["arm1_radial_closed"]["n_tris"] += 1e-6
        with self.assertRaises(vr.ReplayMismatchError):
            vr.verify_known_geometry_replay(drift, frozen, check_disk_hashes=False)
        ai = json.loads((HERE / "corrected-sheet-receipt.json").read_text())
        for tol in (float("nan"), float("inf"), -1.0):
            with self.subTest(tolerance=tol):
                with self.assertRaises(vr.ReplayMismatchError):
                    vr.verify_known_geometry_replay(frozen, frozen, check_disk_hashes=False, atol=tol)
                with self.assertRaises(vr.ReplayMismatchError):
                    vr.verify_ai_replay(ai, ai, check_disk_hashes=False, atol=tol)

    def test_current_paths_resolve_exact_roster_without_scratch(self):
        from replay_inputs import resolve_sheet, EXPECTED_SHEETS, HISTORICAL_TO_CURRENT
        frozen = json.loads((HERE / "corrected-sheet-receipt.json").read_text())
        resolved, missing = vr.verify_ai_inputs(frozen, repo=HERE.parents[2], study=HERE)
        self.assertFalse(missing)
        for name, path in resolved.items():
            historical = EXPECTED_SHEETS[name]
            expected = HISTORICAL_TO_CURRENT[historical]
            if (HERE.parents[2] / expected).is_file():
                self.assertEqual(path, HERE.parents[2] / expected)
        # Unit fixture bytes exercise the path adapter, not scientific fitting.
        import hashlib
        historical = EXPECTED_SHEETS["pilot_head_hair"]
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            old, new = repo / historical, repo / HISTORICAL_TO_CURRENT[historical]
            digest = hashlib.sha256(b"exact").hexdigest()
            with self.assertRaises(FileNotFoundError):
                resolve_sheet(repo, historical, digest)
            old.parent.mkdir(parents=True); old.write_bytes(b"exact")
            self.assertEqual(resolve_sheet(repo, historical, digest), old)
            new.parent.mkdir(parents=True); new.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                resolve_sheet(repo, historical, digest)
            new.write_bytes(b"exact")
            self.assertEqual(resolve_sheet(repo, historical, digest), new)

    def test_missing_sheet_never_qualifies_live_replay(self):
        frozen = json.loads((HERE / "corrected-sheet-receipt.json").read_text())
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            auditor = repo / "researches/Q1/e4/camera_audit.py"
            auditor.parent.mkdir(parents=True)
            auditor.write_bytes((HERE.parents[2] / "researches/Q1/e4/camera_audit.py").read_bytes())
            resolved, missing = vr.verify_ai_inputs(frozen, repo=repo, study=HERE, allow_missing=True)
            self.assertEqual(resolved, {})
            self.assertEqual(set(missing), set(frozen["sheets"]))
            with self.assertRaises(vr.ReplayMismatchError):
                vr.verify_ai_inputs(frozen, repo=repo, study=HERE)



    def test_drift_status_is_diagnostic_not_verified(self):
        import replay_ai as adapter
        frozen = json.loads((HERE / "corrected-sheet-receipt.json").read_text())
        live = copy.deepcopy(frozen)
        target = live["sheets"]["lumine_ai_head_hair"]["arms"]["arm3_clean_camera_estimates"]["held_estimated_gauge"]
        target["mean_iou"] += 0.0001
        verdict = adapter.replay_status(live, frozen, repo=HERE.parents[2], study=HERE)
        self.assertEqual(verdict["status"], "DRIFT")
        self.assertEqual(verdict["atol"], 1e-12)
        self.assertEqual(verdict["differing_iou_fields"], 1)
        self.assertAlmostEqual(verdict["max_iou_abs_diff"], 0.0001)
        self.assertIn("mean_iou", verdict["first_mismatch"])



if __name__ == "__main__":
    unittest.main()
