import unittest
from reference.pilot.calibration.score_outer_fringe import summarize

class OutlineScore(unittest.TestCase):
    def test_missing_candidate_invalidates_an_eligible_angle_not_coverage(self):
        rows=[dict(y=i,targetX=10,baselineX=14,candidateX=11) for i in range(4)]
        obs={'0':[],'22':rows,'46':[dict(x) for x in rows] }
        _,s=summarize(obs,[0,22,46])
        self.assertEqual(s['equalAngleMean'],[4,1]); self.assertEqual(s['unobservedAngles'],[0])
        obs['46'][2]['candidateX']=None
        per,s=summarize(obs,[0,22,46])
        self.assertIsNone(s['equalAngleMean']);self.assertEqual(s['incompleteCandidateAngles'],[46])
        self.assertEqual(per['46']['missingCandidate'],1)
