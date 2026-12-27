"""Synthetic non-character second instance. The generic primitive must retain
orientation, landmarks and two-manifold topology when dimensions change."""
import unittest,math
import numpy as np
from scratch.pilot.adapters.fit.quad_shell import shell,validate
from scratch.pilot.adapters.fit.fit_subdivision import subdivision_matrix
class QuadShellTests(unittest.TestCase):
    def test_two_scales_and_stable_edges(self):
        def make(s):
            rows=[s*x for x in [-.96,-.71,-.4,-.1,.24,.51,.75,.96]]
            def surf(t,y):
                h=math.sqrt(1-(y/s)**2)*s
                return [h*math.sin(t),y,h*math.cos(t)]
            def port(t,step,outer):
                target=np.array([.28*s*math.cos(t),.035*s+.14*s*math.sin(t),s*.94]);return outer*(1-step)+step*target
            return shell(rows,20,surf,[dict(name='Alternative.test',cell_rect=(7,13,2,5),layers=[.55,1],point=port,floor=lambda r:r.mean(0)-np.array([0,0,.10*s]))],[[0,-s,0],[0,s,0]])
        A,B=make(.85),make(2.6);self.assertEqual(A['faces'],B['faces']);self.assertEqual(A['loops'],B['loops'])
        self.assertTrue(np.allclose(np.asarray(A['vertices'])/.85,np.asarray(B['vertices'])/2.6,atol=2e-7));self.assertEqual(validate(A)['euler'],2)
        mat,fs,adj=subdivision_matrix(len(A['vertices']),A['faces']);self.assertTrue(np.allclose(np.ravel(mat.sum(1)),1));self.assertEqual(len(fs),len(A['faces'])*4)
        val=validate(dict(vertices=(mat@np.asarray(A['vertices'])).tolist(),faces=fs.tolist()));self.assertEqual((val['euler'],val['nonmanifoldEdges'],val['boundaryEdges']),(2,0,0))

class DccRoundtrip(unittest.TestCase):
    def test_vertex_edits_not_new_indices(self):
        from scratch.pilot.adapters.fit.cage_io import write_obj,read_edits
        from pathlib import Path
        from tempfile import TemporaryDirectory
        m={'vertices':[[0,0,0],[1,0,0],[1,1,0],[0,1,0]],'faces':[[0,1,2,3]],'loops':{'rim':[[0,1,2,3]]}}
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.obj';write_obj(m,p);self.assertEqual(read_edits(m,p),m)
            p.write_text(p.read_text().replace('v 0 1 0','v 0 1 .2'));self.assertEqual(read_edits(m,p)['vertices'][-1], [0,1,.2])
            p.write_text(p.read_text().replace('f 1 2 3 4','f 1 3 2 4'))
            with self.assertRaises(ValueError):read_edits(m,p)
