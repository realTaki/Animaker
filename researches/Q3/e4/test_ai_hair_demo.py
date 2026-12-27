"""Model-free handoff, offset, split, and abstention regression tests."""
import copy
import unittest

import numpy as np
import run_ai_hair_demo as demo


class CameraHandoffTests(unittest.TestCase):
    def setUp(self):
        self.masks = []
        for i in range(8):
            m = np.zeros((demo.SIZE, demo.SIZE), dtype=bool)
            m[20+i:40+i, 30:50] = True
            self.masks.append(m)
        self.audit = {
            "audit_status": "VALID", "inliers": [0, 1, 2, 3, 4, 6], "conflicts": [5, 7],
            "per_view": [
                {"panel": i, "status": "CONFLICT" if i in (5, 7) else "INLIER",
                 "nominal_yaw": i*45., "estimated_yaw": i*45. + 2., "estimated_dx": 3.}
                for i in reversed(range(8))
            ],
        }

    def test_actual_schema_and_offset_sign(self):
        plan = demo.prepare_comparison(self.masks, self.audit)
        self.assertEqual(plan["estimated_yaws"], [2., 47., 92., 137., -178., -133., -88., -43.])
        self.assertEqual(plan["estimated_dx_128"], [4]*8)
        self.assertEqual(plan["clean_fit_panels"], (0, 1, 2, 4))
        m = plan["corrected_masks"][0]
        self.assertTrue(m[20:40, 26:46].all())
        self.assertEqual(m.sum(), 400)
        self.assertFalse(m[:, 46:].any())
        self.assertEqual(self.masks[0].sum(), 400)

    def test_split_and_matched_camera_comparison(self):
        fit_calls, render_calls = [], []
        def fake_fit(masks, yaws, target, scale, **kw):
            fit_calls.append((masks, yaws, kw))
            return dict(tris_xyz=np.array([len(fit_calls)]), n_tris=1, n_active_locks=0,
                        n_controls=0, eval_calls=1, runtime_sec=0.)
        def fake_render(tris, target, scale, yaw, elev, **kw):
            render_calls.append((int(tris[0]), yaw))
            i = 3 if yaw in (135., 137.) else 6
            m = self.masks[i]
            return demo.ca.shift_x_2d(m, -4) if yaw in (137., -88.) else m
        result = demo.compare(self.masks, self.audit, fit=fake_fit, render=fake_render)
        arms = result["arms"]
        self.assertEqual([a["training_panels"] for a in arms.values()],
                         [[0, 1, 2, 4, 5, 7], [0, 1, 2, 4], [0, 1, 2, 4]])
        self.assertEqual([ys for _, ys, _ in fit_calls],
                         [[0.,45.,90.,-180.,-135.,-45.],[0.,45.,90.,-180.],[2.,47.,92.,-178.]])
        self.assertEqual([masks[0].sum() for masks, _, _ in fit_calls], [400]*3)
        self.assertEqual(fit_calls[2][0][0][20,26], True)
        self.assertEqual(fit_calls[1][0][0][20,26], False)
        self.assertTrue(all(kw == demo.FIT_OPTIONS for _, _, kw in fit_calls))
        self.assertEqual(render_calls, [(a, y) for a in (1,2,3) for y in (135.,-90.,137.,-88.)])
        self.assertTrue(all(a[g]["mean_iou"] == 1 for a in arms.values()
                            for g in ("held_nominal_gauge", "held_estimated_gauge")))

    def test_invalid_audit_never_fits(self):
        for status in ("ABSTAIN_MASK_UNRELIABLE", None):
            with self.subTest(status=status):
                self.audit["audit_status"] = status
                with self.assertRaises(demo.Abstain):
                    demo.compare(self.masks, self.audit,
                                 fit=lambda *a, **kw: self.fail("Abstention fitted a model"))

    def test_schema_missing_old_field_fallback_and_invalid_numbers(self):
        for key, value in (("estimated_yaw", None), ("estimated_dx", None),
                           ("estimated_yaw", float("nan")), ("estimated_dx", 30),
                           ("estimated_yaw", True), ("nominal_yaw", 999),
                           ("status", "CONFLICT"), ("panel", 3)):
            with self.subTest(key=key, value=value):
                a = copy.deepcopy(self.audit)
                row = a["per_view"][-1]  # panel zero
                if value is None:
                    del row[key]
                    row["final_yaw_deg"] = 0.
                    row["est_yaw_deg"] = 0.
                else:
                    row[key] = value
                with self.assertRaises(demo.Abstain):
                    demo.prepare_comparison(self.masks, a)

    def test_invalid_partition_and_insufficient_views(self):
        for inliers, conflicts in (([0,1,2,3,4,6], [4,5,7]), ([0,1,2], [3,4,5,6,7])):
            with self.subTest(inliers=inliers):
                a = copy.deepcopy(self.audit)
                a.update(inliers=inliers, conflicts=conflicts)
                for row in a["per_view"]:
                    row["status"] = "INLIER" if row["panel"] in inliers else "CONFLICT"
                with self.assertRaises(demo.Abstain):
                    demo.prepare_comparison(self.masks, a)

    def test_training_foreground_clipping_abstains(self):
        self.masks[0][20:40, :3] = 1
        with self.assertRaisesRegex(demo.Abstain, "clips"):
            demo.prepare_comparison(self.masks, self.audit)


if __name__ == "__main__":
    unittest.main()
