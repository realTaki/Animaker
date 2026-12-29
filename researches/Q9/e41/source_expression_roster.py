"""Prospective actual authored native expression timing and source-neutral camera gauge, no pose fit."""
import sys,json,numpy as np
from pathlib import Path
from source_qualify import D,C,S,SHA
sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
def native_time_roster(g):
 out=[]
 for a in g.doc.get('animations',[]):
  tracks=[c for c in a['channels']if c['target']['path']=='weights']
  if not tracks:continue
  keys=g.clip_keys(a['name']);vals=[]
  for t in keys:
   moved=g._at_time(a['name'],float(t));score=sum(np.abs(v).sum()for (i,k),v in moved.items()if k=='weights');vals.append(float(score))
  i=int(np.argmax(vals));j=i+1 if i+1<len(keys)else i-1
  assert i!=j
  out.append({'native_clip':a['name'],'held_peak_time':float(keys[i]),'actual_peak_sum_abs_authored_weights':vals[i],'held_adjacent_midpoint_time':float((keys[i]+keys[j])*.5),'actual_clip_key_count':len(keys),'native_weight_channel_count':len(tracks)})
 return out
res={}
for role,p in S.items():
 g=PosedGLB(p);name='Face/0'if role=='Pilot'else 'Explicit low polygon head/0';part=g.parts(only=(name,))[0];P=part.points;center=(P.min(0)+P.max(0))*.5;span=float(max(P.max(0)-P.min(0))*1.30);xs={'source_sha256':SHA(p),'source_author_neutral_actual_camera_center':center.tolist(),'source_author_neutral_actual_camera_span':span,'source_reference_mesh':name,'actual_native_weight_clip_roster':native_time_roster(g),'fixed_camera_yaws':[0,45]}
 if role=='Pilot':
  assert not xs['actual_native_weight_clip_roster'];xs['actual_author_direct_control_roster']=[{'label':'neutral','morphs':{}},{'label':'Lips .38','morphs':{'Lips_part':.38}},{'label':'Lips 1','morphs':{'Lips_part':1.}},{'label':'Blink 2/3 + lips','morphs':{'Blink_2_3':1.,'Lips_part':.65}},{'label':'Blink + lips','morphs':{'Blink':.75,'Lips_part':.5}},{'label':'Native Idle_Look + direct lips','clip':'Idle_Look','time':g.clip_length('Idle_Look')*.37,'morphs':{'Lips_part':.67}}]
 res[role]=xs
(D/'actual-source-expression-roster.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
