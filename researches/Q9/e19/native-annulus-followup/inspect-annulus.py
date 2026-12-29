"""Read-only source-topology qualification: determine natural actual native shoulder-arm cuff pair.
All source interior here evaluator-only; not exported to fitter.
"""
from pathlib import Path
import sys,json,hashlib,collections
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0,'${ANIMAKE_ORIGINAL_QUALIFICATION_ROOT}');import render
D=Path(__file__).parent;src=np.load(D/'native-akane-private.npz');P,F=src['P'],src['F'];names=list(src['joints']);B=src['bind'];origin=B[names.index('UpperArm_L'),:3,3]
# Raw original face directions, boundary extraction. Face adjacency only.
allE=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);E,iv,c=np.unique(np.sort(allE,axis=1),axis=0,return_inverse=True,return_counts=True)
ef=np.tile(np.arange(len(F)),3);order=np.argsort(iv);edges2=np.flatnonzero(c==2);start=np.r_[0,np.cumsum(c)[:-1]][edges2]
f0=ef[order[start]];f1=ef[order[start+1]];A=coo_matrix((np.ones(2*len(f0)),(np.r_[f0,f1],np.r_[f1,f0])),shape=(len(F),len(F))).tocsr()
def group(mask,M):
 I=np.flatnonzero(mask);n,c=connected_components(A[I][:,I]);j=np.argmin(np.linalg.norm(P[F[I]].mean(1)-M,axis=1));kk=I[c==c[j]];S=np.zeros(len(F),bool);S[kk]=True;return S
def topology(mask):
 ff=F[mask];v=np.unique(ff);e=np.vstack([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]);E,ix,c=np.unique(np.sort(e,axis=1),axis=0,return_index=True,return_counts=True);bd=e[ix[c==1]];deg=collections.Counter(bd.ravel().tolist());loops=[];bad=any(v!=2 for v in deg.values())
 if not bad:
  p={a:b for a,b in bd};left=set(p)
  if len(left)!=len(bd):bad=True
  while left and not bad:
   i=min(left);L=[i]
   while p[L[-1]]!=i:
    z=p[L[-1]]
    if z in L or z not in p:bad=True;break
    L.append(z)
   left-=set(L)
   if bad:break
   loops.append(np.array(L))
 stats={'T':len(ff),'V':len(v),'Euler':len(v)-len(E)+len(ff),'nonmanifold':int((c>2).sum()),'badBoundary':bad,'unweightedRawV':int((~src['validWeightRows'][v]).sum()),'loops':[{'count':len(l),'boundsM':[P[l].min(0).tolist(),P[l].max(0).tolist()],'centerM':P[l].mean(0).tolist(),'zSpanMm':float(np.ptp(P[l,2])*1000),'ySpanMm':float(np.ptp(P[l,1])*1000)}for l in loops]}
 return stats,loops
# Scan limited candidate source selectors, not fit attempts. Honest actual source eligibility,
# deterministic before model/held, evaluate anatomical region via old vertex bounds.
rows=[]
for lo in (.055,.065,.075,.085,.095,.105,.115,.125,.135,.145):
 for ylo in (.970,.995,1.015,1.035):
  hi=.209
  Q=P[F];mask=(Q[:,:,0]>=lo).all(1)&(Q[:,:,0]<=hi).all(1)&(Q[:,:,1]>=ylo).all(1)
  if mask.sum()==0:continue
  S=group(mask,np.array([.17,1.12,0]))
  stats,ls=topology(S);rows.append({'xlo':lo,'xhi':hi,'ylo':ylo,**stats})
  if stats['Euler']==0 and not stats['badBoundary']and len(ls)==2:
   print(lo,ylo,stats['T'],[(len(l),np.round(P[l].mean(0),3),np.round(P[l].min(0),3),np.round(P[l].max(0),3))for l in ls])
(D/'actual-native-source-ring-scan.json').write_text(json.dumps(rows,indent=2)+'\n')
# Actual source geometry view, profile, oblique, under-arm elevated? Camera pitched −30 sees under joint.
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',16);H=420
views=[(0,0),(45,0),(90,0),(135,0),(-90,-25),(45,-30),(45,30),(180,0)]
im=Image.new('RGB',(4*H,2*(H+25)),'white');d=ImageDraw.Draw(im)
for k,(yaw,pitch) in enumerate(views):
 _,cl,wi,_,_,_=render.render(P-origin,F,yaw,pitch,.31,H);a=np.stack([cl]*3,-1);a[wi<90]=[60,95,120];tile=Image.fromarray(a);im.paste(tile,((k%4)*H,(k//4)*(H+25)));d.text(((k%4)*H+4,(k//4)*(H+25)+H+3),f'Actual native source {yaw:+d}/{pitch:+d}',font=font,fill='black')
im.save(D/'actual-akane-shoulder-source-wire.jpg',quality=94)
