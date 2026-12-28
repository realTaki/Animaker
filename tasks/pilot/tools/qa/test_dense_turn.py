from unittest import TestCase
from scratch.pilot.adapters.fit.dense_turn import select_views,distance,balance_observations
class TestDenseTurn(TestCase):
 def test_whole_sector_wrap_and_repeated_pass(self):
  rows=[dict(frame=i,yaw=y,confidence=.91) for i,y in enumerate(range(-180,180,3))]
  rows+= [dict(frame=500,yaw=179.8,confidence=.62),dict(frame=501,yaw=48.,confidence=1.,usable=False)]
  out,met=select_views(rows,[(180,9),(40,7)],step=6,buffer=3)
  self.assertTrue(all((min(distance(v['yaw'],180)-9,distance(v['yaw'],40)-7)<=0)==(v['split']=='holdout') for v in out))
  self.assertTrue(all(min(distance(v['yaw'],180)-9,distance(v['yaw'],40)-7)>3 for v in out if v['split']=='fit'))
  self.assertLess(met['maxGapDeg'],16);self.assertNotIn(501,{q['frame'] for q in out})
  self.assertEqual(len({(q['split'],q['bin']) for q in out}),len(out))
 def test_unique_and_weight(self):
  r=dict(frame=1,yaw=0.,confidence=1)
  with self.assertRaises(ValueError):select_views([r,r],[(180,10)])
  rows=[dict(frame=1,weight=1.,confidence=.5),dict(frame=1,weight=1.,confidence=.5),dict(frame=2,weight=1.)]
  a=balance_observations(rows);self.assertAlmostEqual(sum(q['weight'] for q in a if q['frame']==1),a[-1]['weight']*.5)
