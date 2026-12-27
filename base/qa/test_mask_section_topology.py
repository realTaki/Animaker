import unittest
import numpy as np
from base.fit.mask_row_inverse import Frame,MaskView,orbit_basis
from base.fit.mask_section_topology import *
# Exact independently authored analytic circle-union silhouettes. No imported
# geometry, identifiers, source pixels, role data or external model constants.
F=Frame(np.zeros(3),1.0)
YS=[0.,45.,90.,180.,-45.,-90.]
N=160
S=120.0
def synthetic_views(fork,hide=False,one_gap=False):
    world_x=(np.arange(N)+.5-N/2)/S;world_z=(N/2-np.arange(N)-.5)/S;obs=[]
    for k,y in enumerate(YS):
        r=orbit_basis(y);m=np.zeros((N,N),bool)
        for j,z in enumerate(world_z):
            t=.5-z
            if not 0<=t<1:continue
            radius=.16*(1-.55*t)
            shift=max(0.,t-.35)*.51 if fork else 0.
            centers=np.array([[shift,shift*.48],[-shift,-shift*.48]])@r[0,:2]
            for v in centers:m[j]|=np.abs(world_x-v)<radius
        # Unknown stripe is an occluder, not negative evidence of physical hole.
        known=np.ones_like(m)
        if hide and k in [0,1,2,3,4,5]:
            known[70:120,76:84]=False;m[~known]=False
        # one conflicting gap by known background in only a single view.
        if one_gap and k==0:m[70:116,76:84]=False
        obs.append(SectionObservation(MaskView(m,r,np.zeros(3),S,str(y)),known))
    return obs
class SectionTests(unittest.TestCase):
    def test_connected_and_forked(self):
        a=inspect_sections(synthetic_views(False),F);b=inspect_sections(synthetic_views(True),F)
        print('single/fork actual robust run',a['longest_confirmed_run'],b['longest_confirmed_run'])
        self.assertEqual(a['longest_confirmed_run'],0)
        self.assertEqual(b['model_class'],'single_connected_section_unsupported')
        self.assertGreaterEqual(b['longest_confirmed_run'],5)
        self.assertTrue(any(r['component_count']>=2 and r['nonparallel_gap_pair'] for r in b['rows']))
    def test_occlusion_and_one_view_conflict(self):
        a=inspect_sections(synthetic_views(False,hide=True),F)
        b=inspect_sections(synthetic_views(False,one_gap=True),F)
        self.assertEqual(a['longest_confirmed_run'],0)
        self.assertEqual(b['longest_confirmed_run'],0)
        self.assertTrue(any(r['complete_views']<len(YS) for r in a['rows']))
        self.assertTrue(any(r['status']=='one_or_ambiguous_gap' for r in b['rows']))
    def test_empty_vs_missing_and_inconsistent(self):
        ob=synthetic_views(False)
        # Frame extends beyond true surface: no fabricated occupancy.
        f=Frame(F.center,1.2);a=inspect_sections(ob,f)
        self.assertTrue(any(r['status']=='empty' for r in a['rows']))
        oc=[]
        for o in ob:
            m=o.view.mask.copy();known=np.ones_like(m);known[:25]=False;m[~known]=False
            oc.append(SectionObservation(MaskView(m,o.view.R,o.view.target,o.view.scale,o.view.name),known))
        b=inspect_sections(oc,f);self.assertTrue(any(r['status']=='unobserved' for r in b['rows']))
        o=ob[0];m=o.view.mask.copy();m[75:90]=False
        c=inspect_sections([SectionObservation(MaskView(m,o.view.R,o.view.target,o.view.scale,o.view.name))]+ob[1:],F)
        self.assertTrue(any(r['status']=='inconsistent_empty_vs_positive' for r in c['rows']))
    def test_validation(self):
        o=synthetic_views(False)[0]
        k=np.ones_like(o.view.mask);k[o.view.mask]=False
        with self.assertRaises(ValueError):SectionObservation(o.view,k)
        with self.assertRaises(ValueError):SectionObservation(MaskView(o.view.mask,orbit_basis(0,15),o.view.target,o.view.scale))
    def test_known_masks_and_config_guards(self):
        o=synthetic_views(False)[0]
        for invalid in (np.nan,np.inf,-1.,.5,2.,42.):
            k=np.ones(o.view.size,float);k[0,0]=invalid
            with self.subTest(known_value=invalid),self.assertRaises(ValueError):SectionObservation(o.view,k)
        k=np.ones(o.view.size,np.uint8)*255;c=SectionObservation(o.view,k)
        k[:]=0;self.assertTrue(c.known.all())
        with self.assertRaises(ValueError):c.known[0,0]=False
        for kw in (dict(rows=10.2),dict(resolution=np.nan),dict(resolution=10000),
                   dict(rows=True),dict(rows=1024,resolution=512),dict(half_extent=np.inf),
                   dict(vertical_slack_rows=-1),dict(lateral_slack_pixels=200),
                   dict(minimum_gap_pixels=0),dict(minimum_component_area=np.nan),
                   dict(minimum_angle_deg=0.),dict(minimum_angle_deg=np.nan),
                   dict(minimum_consecutive=50),dict(minimum_consecutive=2.5)):
            with self.subTest(config=kw),self.assertRaises(ValueError):SectionConfig(**kw)
    def test_extreme_calibration_bounded(self):
        # Valid scalar ranges but projected grid radius ~1e22 pixels.
        # Never allocate a dilation kernel based on that unbounded radius.
        m=np.zeros((20,20),bool);m[4:16,6:14]=1
        extreme=[SectionObservation(MaskView(m,orbit_basis(y),np.zeros(3),1e12,str(y)))for y in [0,90,180,-90]]
        z=inspect_sections(extreme,Frame(np.zeros(3),1e12),SectionConfig(rows=11,resolution=32))
        self.assertEqual(z['longest_confirmed_run'],0)
        self.assertTrue(any(r['status'] in ('unobserved','empty','unbounded_or_grid_clipped') for r in z['rows']))
        # Large finite world coordinates may overflow projection arithmetic;
        # fail explicitly before converting to int, without numeric warnings.
        views=[SectionObservation(MaskView(m,orbit_basis(y),np.array([-1e308,0,0]),100.))for y in [0,90,180,-90]]
        with self.assertRaisesRegex(ValueError,'nonfinite horizontal'):inspect_sections(views,Frame(np.array([1e308,0,0]),1.),SectionConfig(rows=11,resolution=32))
        # A finite but very far offscreen projected grid is unknown, not a
        # wrapped integer camera coordinate or fabricated solid evidence.
        near=[SectionObservation(MaskView(m,orbit_basis(y),np.array([-1e20,-1e20,0]),1.))for y in [0,90,180,-90]]
        result=inspect_sections(near,Frame(np.array([1e20,1e20,0]),1.),SectionConfig(rows=11,resolution=32))
        self.assertEqual(result['longest_confirmed_run'],0)
if __name__=='__main__':unittest.main(verbosity=2)
