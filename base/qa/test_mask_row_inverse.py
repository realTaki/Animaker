import unittest,numpy as np
from collections import Counter
from base.fit.mask_row_inverse import *
# Independent synthetic test material; NEVER reuses game sample coordinates/parameters or platform images.
Q=np.array([-.06,.05,.13,-.07,.10,.15, .03,-.07,.10,.08,-.05,.02, .09,.16,.13,.10,.05, .035,.05,.04,.027,.013, .10,-.26,.17,.4])
FA=Frame(np.array([.02,-.04,.1]),.8)
CFG=PatchConfig()
def make_truth_view(y,e,P,I,N=144):
    R=orbit_basis(y,e);m=np.zeros((N,N),bool);m[N//2,N//2]=True
    v=MaskView(m,R,np.zeros(3),N/1.25,f'{y}_{e}')
    return MaskView(render_mask(P,I,v),R,v.target,v.scale,v.name)
class PatchTests(unittest.TestCase):
    def test_jac_and_single_tip(self):
        t=np.linspace(0,1,33);phi=np.linspace(0,2*np.pi,len(t));P,J=continuous_patch(Q,t,phi,True);fd=np.zeros_like(J)
        for k in range(26):
            x=np.zeros(26);x[k]=1e-6;fd[:,:,k]=(continuous_patch(Q+x,t,phi)-continuous_patch(Q-x,t,phi))/(2e-6)
        self.assertLess(np.max(abs(fd-J)),1e-7)
        p,I=tessellate_patch(Q,FA);self.assertEqual(p.shape,(385,3));self.assertEqual(I.shape,(756,3))
        a=np.cross(p[I[:,1]]-p[I[:,0]],p[I[:,2]]-p[I[:,0]])
        self.assertGreater(np.min(np.linalg.norm(a,axis=1)),1e-8)
        edges=Counter(tuple(sorted((int(a),int(b)))) for f in I for a,b in zip(f,np.roll(f,-1)))
        self.assertEqual(sum(v==1 for v in edges.values()),CFG.sides)
        self.assertLessEqual(max(edges.values()),2)
        self.assertEqual(np.sum(np.isclose(p[:,2],p[:,2].min(),atol=1e-8)),1)
    def test_real_mask_fit_and_holdout(self):
        # True continuous shape adds independent non-spline deformation to prevent identity-copy fit.
        p,I=tessellate_patch(Q,FA,PatchConfig(rings=64,sides=24))
        t=.5-(p[:,2]-FA.center[2])/FA.height;p[:,0]+=.006*np.sin(2*np.pi*t);p[:,1]+=.009*np.sin(3*np.pi*t)
        fit=[make_truth_view(y,0,p,I) for y in [0,45,90,180,-45,-90]]
        validation=[make_truth_view(45,20,p,I),make_truth_view(-45,-20,p,I)]
        held=[make_truth_view(y,e,p,I) for y,e in [(22.5,10),(-22.5,-10),(67.5,-20),(-67.5,15),(157.5,0),(-157.5,0)]]
        result=fit_patch(fit,validation);self.assertLess(result['jac_fd_max_abs'],1e-4);self.assertTrue(np.isfinite(result['P']).all())
        old=validation_score(result['initial_q'],result['frame'],held,CFG);new=validation_score(result['q'],result['frame'],held,CFG)
        print('synthetic held IoU',old,new,'selected',result['lambda_selected'],'val',result['validation_scores'],'nfev',result['nfev'])
        self.assertGreater(new,old+.02) # positive role-free mechanism gate, independent source
        self.assertGreaterEqual(result['lambda_selected'],0.25)
        self.assertEqual(result['P'].shape,(385,3));self.assertEqual(result['I'].shape,(756,3))
        self.assertTrue(result['nfev']<=CFG.nfev)
        with self.assertRaises(ValueError):fit_patch(fit,[fit[0]])
    def test_topology_ambiguity_and_crop(self):
        m=np.zeros((100,100),bool);m[20:60,30:70]=1;m[60:80,30:44]=1;m[60:80,56:70]=1
        views=[MaskView(m,orbit_basis(y),np.zeros(3),100.,str(y)) for y in [0,90,180,-90]]
        f=infer_frame(views);ts,Y,OK,D,sig=local_row_observations(views,f)
        self.assertTrue(all(s['disjoint_rows']>=13 for s in sig))
        c=m.copy();c[0,0]=True
        with self.assertRaises(ValueError):MaskView(c,orbit_basis(0),np.zeros(3),100.)
    def test_public_input_validation(self):
        m=np.zeros((20,20),float);m[4:16,6:14]=1
        for invalid in (np.nan,np.inf,-1.,.5,2.,42.):
            a=m.copy();a[5,7]=invalid
            with self.subTest(mask_value=invalid),self.assertRaises(ValueError):
                MaskView(a,orbit_basis(0),np.zeros(3),20.)
        with self.assertRaises(ValueError):MaskView(m.astype(str),orbit_basis(0),np.zeros(3),20.)
        for invalid in (np.nan,np.inf,0.,-1.,True,[20.]):
            with self.subTest(scale=invalid),self.assertRaises(ValueError):
                MaskView(m,orbit_basis(0),np.zeros(3),invalid)
        r=orbit_basis(0);tar=np.zeros(3);original=np.uint8(m*255)
        v=MaskView(original,r,tar,20.)
        original[:]=0;r[:]=0;tar[:]=1
        self.assertTrue(v.mask.any());self.assertTrue(np.allclose(v.R,orbit_basis(0)));self.assertFalse(v.target.any())
        with self.assertRaises(ValueError):v.mask[5,7]=False
        with self.assertRaises(ValueError):v.R[0,0]=0.
        for h in (np.nan,np.inf,0.,-1.,True,[1.]):
            with self.subTest(height=h),self.assertRaises(ValueError):Frame(np.zeros(3),h)
        for c in ([0,1],[0,np.nan,0],[0,np.inf,0]):
            with self.subTest(center=c),self.assertRaises(ValueError):Frame(c,1.)
        c=np.ones(3);f=Frame(c,1.);c[:]=0;self.assertTrue(f.center.all())
        t=np.array([.3,.7]);phi=np.array([0.,1.])
        for v in (np.nan,np.inf,-np.inf):
            with self.assertRaises(ValueError):continuous_patch(Q,np.array([.3,v]),phi)
            with self.assertRaises(ValueError):continuous_patch(Q,t,np.array([0.,v]))
        for k,x in ((12,0.),(20,-.01),(0,np.nan)):
            q=Q.copy();q[k]=x
            with self.assertRaises(ValueError):continuous_patch(q,t,phi)
        with self.assertRaises(ValueError):tessellate_patch(Q,object())
        for kw in (dict(rings=4.5),dict(sides=np.nan),dict(rows=65537),dict(rings=True),
                   dict(rings=1024,sides=256),dict(nfev=100000),dict(sigma=np.inf),
                   dict(softmax_temp=0.),dict(min_validation_gain=np.nan),
                   dict(min_validation_gain=-.1),dict(gap_pixels=0),dict(blend_grid=(0.,np.nan)),
                   dict(blend_grid=(0.,.8,.2)),dict(blend_grid=(0.,0.,1.)),
                   dict(blend_grid=(0.,1.1)),dict(blend_grid=None)):
            with self.subTest(config=kw),self.assertRaises(ValueError):PatchConfig(**kw)
    def test_nonfinite_mesh_projection_rejected(self):
        m=np.zeros((20,20),bool);m[4:16,6:14]=1
        v=MaskView(m,orbit_basis(0),np.array([-1e308,0,0]),100.)
        P=np.array([[1e308,0,0],[1e308,0,1],[1e308,1,0]])
        with self.assertRaisesRegex(ValueError,'nonfinite mesh camera'):render_mask(P,np.array([[0,1,2]]),v)
if __name__=='__main__':unittest.main(verbosity=2)
