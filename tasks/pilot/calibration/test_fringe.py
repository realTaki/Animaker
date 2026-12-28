"""The authoring compiler fits *residuals* from the actual stored rest state."""
from pathlib import Path
import json,unittest
import numpy as np
from reference.pilot.calibration.fit_static_fringe import apply_offsets,offsets_at_capture
ROOT=Path(__file__).resolve().parents[1]
class FringeCompile(unittest.TestCase):
    def test_historical_replay_and_measured_nonzero_rest(self):
        read=lambda n:json.loads((ROOT/'profile'/n).read_text())
        r=read('pilot-fringe-turntable.json');p=read('pilot-form.json');q=apply_offsets(r,p)
        self.assertEqual(p,q)
        r['baselineOffsetsMm']=offsets_at_capture(p,r['leafIds'])
        qq=apply_offsets(r,q)
        for i in r['leafIds']:
            np.testing.assert_allclose(qq['hair']['leaves'][i-1]['restTipOffsetMm'],2*np.asarray(r['baselineOffsetsMm'][str(i)]))
        self.assertEqual(qq,apply_offsets(r,qq))

if __name__=='__main__':unittest.main()
