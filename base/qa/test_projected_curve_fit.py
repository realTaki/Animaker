"""Math/API regression fixtures only, not modeling evidence."""
import copy
import unittest
import numpy as np
from base.qa.render_views import Camera
from base.fit.projected_curve_fit import fit_projected_quadratic, quadratic_bezier


def control(p):
    return {"status":"conditional_control","xyz":np.asarray(p).tolist(),
            "uncertainty_scope":"analytical API fixture, not observed model"}


def fixture(perspective=False, straight=False):
    C = np.array([[-.03,.93,.02],[.015,.85,-.035],[.06,.94,.025]])
    if straight:
        C[1]=(C[0]+C[2])/2
    world=quadratic_bezier(C,np.linspace(0,1,65))
    cams=[Camera([.01,.9,.0],.35,y,p,(360,420),.8 if perspective else None)
          for y,p in [(-70,0),(-8,11),(48,-7),(93,0),(27,5)]]
    obs=[{"view_id":str(i),"role":"train" if i<3 else "held","visibility":"visible",
          "camera":cam,"polyline_px":cam(world)[:,:2].tolist(),"sigma_px":None}
         for i,cam in enumerate(cams)]
    return C,obs


def run(controls,views,**kwargs):
    opts={"control_offset_limit_m":.12,"min_train_views":3,"min_held_views":2}
    opts.update(kwargs)
    return fit_projected_quadratic(views,control(controls[0]),control(controls[2]),**opts)


class ProjectedCurveFit(unittest.TestCase):
    def test_quadratic_endpoints_and_scalar(self):
        C=np.array([[0,1,0],[.1,0,.2],[.2,1,.3]])
        np.testing.assert_array_equal(quadratic_bezier(C,[0,1]),C[[0,2]])
        np.testing.assert_allclose(quadratic_bezier(C,.5),(C[0]+2*C[1]+C[2])/4)
        with self.assertRaises(ValueError):quadratic_bezier(C,[-.1,1])
        with self.assertRaises(ValueError):quadratic_bezier(C,np.nan)

    def test_orthographic_and_perspective_math(self):
        for perspective in (False,True):
            C,v=fixture(perspective);r=run(C,v)
            self.assertEqual(r["status"],"accepted",r)
            np.testing.assert_allclose(r["controls_world_m"],C,atol=3e-5)
            self.assertEqual(r["data_rank"],3)
            self.assertLess(r["mean_held_curve_rms_px"],.03)
            self.assertGreater(r["held_mean_rms_relative_gain"],.99)

    def test_held_observation_change_cannot_change_fit(self):
        C,v=fixture();a=run(C,v)
        w=copy.deepcopy(v)
        for row in w:
            if row["role"]=="held":
                row["polyline_px"]=(np.asarray(row["polyline_px"])+[0,15]).tolist()
        b=run(C,w)
        self.assertEqual(a["status"],"accepted")
        self.assertEqual(b["status"],"rejected")
        self.assertEqual(b["reason"],"held_endpoint_semantic_gate")
        self.assertNotIn("controls_world_m",b)
        np.testing.assert_array_equal(a["controls_world_m"],b["diagnostic_candidate_controls_world_m"])

    def test_occluded_or_ambiguous_rows_excluded(self):
        C,v=fixture();a=run(C,v)
        v.append({"view_id":"unknown","role":"train","visibility":"ambiguous","polyline_px":[np.nan]})
        b=run(C,v)
        np.testing.assert_array_equal(a["controls_world_m"],b["controls_world_m"])
        self.assertNotIn("quadratic",b["rows"][-1])
        w=copy.deepcopy(v);w[0]["visibility"]="occluded"
        c=run(C,w)
        self.assertEqual(c["reason"],"insufficient_visible_views")
        self.assertNotIn("diagnostic_candidate_controls_world_m",c)

    def test_unqualified_endpoint_fails_closed(self):
        C,v=fixture()
        r=fit_projected_quadratic(v,{"status":"rejected","reason":"occluded"},control(C[2]),control_offset_limit_m=.12)
        self.assertEqual(r["reason"],"unqualified_endpoint")
        self.assertNotIn("controls_world_m",r)
        self.assertNotIn("diagnostic_candidate_controls_world_m",r)
        with self.assertRaises(ValueError):
            fit_projected_quadratic(v,{"status":"conditional_control","xyz":C[0]},control(C[2]),control_offset_limit_m=.12)

    def test_duplicate_ids_and_malformed_observations(self):
        C,v=fixture()
        bad=copy.deepcopy(v);bad[1]["view_id"]=bad[0]["view_id"]
        with self.assertRaises(ValueError):run(C,bad)
        for poly in ([],[[1,2],[np.nan,3]],[[1,2],[1,2]],[[1,2],[500,2]],["a","b"]):
            bad=copy.deepcopy(v);bad[0]["polyline_px"]=poly
            with self.assertRaises(ValueError):run(C,bad)
        bad=copy.deepcopy(v);bad[0]["visibility"]="maybe"
        with self.assertRaises(ValueError):run(C,bad)

    def test_ordered_endpoint_semantics(self):
        C,v=fixture();v[0]["polyline_px"]=v[0]["polyline_px"][::-1]
        r=run(C,v)
        self.assertEqual(r["reason"],"train_endpoint_semantic_gate")
        self.assertNotIn("diagnostic_candidate_controls_world_m",r)

    def test_collinear_camera_roster_is_not_depth_support(self):
        C,v=fixture()
        cam=v[0]["camera"];poly=v[0]["polyline_px"]
        for row in v:
            row["camera"]=cam;row["polyline_px"]=poly
        r=run(C,v)
        self.assertEqual(r["reason"],"ray_geometry_unobservable")
        self.assertNotIn("controls_world_m",r)

    def test_straight_is_valid_comparator_not_forced_curve(self):
        C,v=fixture(straight=True);r=run(C,v)
        self.assertEqual(r["status"],"rejected")
        self.assertNotIn("controls_world_m",r)

    def test_declared_sigma_is_metadata_not_hidden_weight(self):
        C,v=fixture();a=run(C,v)
        for i,row in enumerate(v):row["sigma_px"]=float(i+1)
        b=run(C,v)
        np.testing.assert_array_equal(a["controls_world_m"],b["controls_world_m"])
        self.assertEqual(b["rows"][0]["sigma_px"],1.)

    def test_condition_gate_rejects_without_exportable_controls(self):
        C,v=fixture();r=run(C,v,max_data_condition=1)
        self.assertEqual(r["reason"],"control_unobservable")
        self.assertNotIn("controls_world_m",r)
        self.assertIn("diagnostic_candidate_controls_world_m",r)

if __name__=="__main__":unittest.main()
