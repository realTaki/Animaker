"""Static contract of the accepted low cage sculpt; no private images are needed."""
import json,unittest
from pathlib import Path
import numpy as np
from scratch.pilot.adapters.fit.fit_subdivision import subdivision_matrix
from .fit_nasal_rest import normal

class NasalRest(unittest.TestCase):
    def test_subdivision_hard_pins(self):
        profile=Path(__file__).resolve().parents[1]/'profile'
        cage=json.loads((profile/'pilot-neutral-quads.json').read_text())
        rows=np.asarray(json.loads((profile/'pilot-nasal-rest.json').read_text())['offsetsMm'])
        n=len(cage['vertices']);ids=rows[:,0].astype(int)
        self.assertTrue(np.all(ids==rows[:,0]) and np.all(np.diff(ids)>0) and np.all((ids>=0)&(ids<n)))
        self.assertTrue(np.isfinite(rows).all());self.assertLessEqual(float(np.max(np.linalg.norm(rows[:,1:],axis=1))),3.4)
        D=np.zeros((n,2));D[ids]=rows[:,1:]
        protected={v for k,loops in cage['loops'].items() if not k.startswith('Nasal') for ring in loops for v in ring}
        near={v for f in cage['faces'] if set(f)&protected for v in f}
        self.assertFalse(set(ids)&near)
        s,quads,_=subdivision_matrix(n,cage['faces']);fine=s@D
        for old in protected:
            self.assertTrue(np.all(fine[old]==0))
        self.assertGreater(np.max(np.linalg.norm(fine,axis=1)),1.0)

    def test_unsigned_encoded_normal(self):
        rgb=np.broadcast_to([127.5,127.5,255.],(9,11,3))
        np.testing.assert_allclose(normal(rgb),np.broadcast_to([0,0,1],rgb.shape))

if __name__=='__main__':unittest.main()
