from pathlib import Path
import sys,json,numpy as np,collections,time,hashlib
D=Path(__file__).resolve().parents[1];sys.path.insert(0,str(D/'base/qa'))
from posed_glb import PosedGLB
from mesh_report import mesh_report
from strict_crossing_gate import exact
path=D/'output/willow-rebuilt.glb';m=PosedGLB(path)
cl= json.loads((D/'output/authored-body-hair.json').read_text());hair={x['label'] for x in cl['guide_receipt']};partlist=m.parts();p0=time.monotonic()
print('native parts',len(partlist),flush=True)
reports={}
for part in partlist:
 q=mesh_report(part.points,part.triangles);reports[part.name]=q
 print(part.name,q['triangles'],q['zeroArea'],q['openEdges'],q['overSharedEdges'],q['wronglyTurnedEdges'],q['selfCrossings'],flush=True)
# Actual joined neck seam. Weld assembly only head and torso; retain intentional eye/mouth apertures.
sel=[p for p in partlist if p.name.split('/')[0]in ('head','visible upper torso and neck seat')]
assert len(sel)==2
p=np.vstack([x.points for x in sel]);f=np.vstack([sel[0].triangles,sel[1].triangles+len(sel[0].points)])
neck=mesh_report(p,f)
print('head+torso',neck,flush=True)
# Aggregate exact cross-pair geometry via native pose arrays; distinguish candidate-specific groups.
def cat(n):
 n=n.split('/')[0]
 if n in hair:return 'hair'
 if n in {'head','eye.R','eye.L','mouth','visible upper torso and neck seat'}:return 'head_torso'
 if 'coat' in n or 'sleeve' in n:return 'coat'
 if any(t in n for t in ['corset','neckline','shorts','belt','buckle','sheath','hilt']):return 'wardrobe'
 return 'limbs'
def aggregate(parts):
 P=[];F=[];ownership=[];off=0
 for i,x in enumerate(parts):
  # weld each part internally; cross parts retain identities even when physically touching.
  v,iv=np.unique(x.points,axis=0,return_inverse=True);ff=iv.ravel()[x.triangles]
  P.append(v);F.append(ff+off);off+=len(v);ownership.extend([i]*len(ff))
 p=np.vstack(P);f=np.vstack(F);owner=np.array(ownership)
 pairs=exact(p,f,np.ones(len(f),bool));o=owner[pairs];c=collections.Counter()
 for i,j in o:
  if i==j:continue
  k=tuple(sorted([cat(parts[i].name),cat(parts[j].name)]));c[' × '.join(k)]+=1
 return int(len(pairs)),int((o[:,0]==o[:,1]).sum()),dict(c),collections.Counter(tuple(sorted([parts[i].name,parts[j].name]))for i,j in o if i!=j)
total,internal,cross,details=aggregate(partlist)
print('actual strict all',total,'internal',internal,'cross',cross,'top',details.most_common(10),flush=True)
# Selected mid-animation native posed mesh evidence (actual joint/morph evaluated; no physical promotion).
times=[0,1,2,3,4];pose=[]
for t in times:
 parts=m.parts(clip='Willow_idle_turn_demo',time=t)
 maxd=max(np.linalg.norm(x.points-y.points,axis=1).max()for x,y in zip(parts,partlist))
 pose.append({'time_s':t,'max_native_vertex_motion_m':float(maxd),'n_parts':len(parts)})
# Avoid a claim of every pose collision-tested; actual tracked rest contacts plus selected motion evidence.
out={'candidate_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rest_parts':reports,'head_torso_joined':neck,'all_rest_strict_pairs':total,'same_primitive_pairs':internal,'cross_primitive_by_group':cross,'top_exact_cross_pair_counts':[{'parts':list(k),'pairs':int(v)}for k,v in details.most_common(25)],'native_pose_motion_samples':pose,'seconds':time.monotonic()-p0,'scope':'Strict noncoplanar facet penetration only. Closed intended physical contacts vs unintended crossings require review; this records all raw pair counts, not a production pass. No continuous motion or facial articulation gate.'}
(D/'output/physical-qa.json').write_text(json.dumps(out,indent=2)+'\n');print('complete',out['seconds'],flush=True)
