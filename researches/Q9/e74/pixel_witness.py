"""Read-only geometric depth-tie proxy on exact already saved source stock worlds and changed pixels.
No new native state, rendering, candidate, shader simulation or metric changes.
"""
from source import *
import itertools
r=J(D/'result.json');b=J(D/'held-render/receipt.json');rec={q['id']:q for q in b['records']}
O=[]
for role,(src,*_)in SOURCE.items():
 d,rows,raw=analyze(role,src.read_bytes());P=np.load(D/'private-permutations'/f'{role}.npz')
 ordered=sorted(rows,key=lambda v:v['nodeID']);nf=[];ids=[];face=[];order=[];side=[];off=0
 flags={z['node']:z['vals'][0]for z in []} # actual source loaded material flags below
 flags={z['id']:z['vals'][0]for z in b['roles'][role+'-A']['actualMaterialFlags']}
 for z in ordered:
  a=z['accessorID'];F=raw[a].astype(np.int64);n=len(F);nf.append(F+off);off+=z['actualDeclaredVertices']
  ids.append(np.full(n,z['nodeID']));face.append(np.arange(n));order.append(np.argsort(P[f'a{a}']));side.append(np.full(n,flags[z['nodeID']][4]))
 F=np.concatenate(nf);node=np.concatenate(ids);i0=np.concatenate(face);i1=np.concatenate(order);side=np.concatenate(side)
 for c in r['roles'][role]['actualCases']:
  if not c['actualRGBAChangedPixels']:continue
  with np.load(D/'held-render'/f'{c["sourceFrame"]}.npz')as z:a=z['color'];W=z['world']
  with np.load(D/'held-render'/f'{c["candidateFrame"]}.npz')as z:q=z['color']
  assert len(W)==off and np.array_equal(W,np.load(D/'held-render'/f'{c["candidateFrame"]}.npz')['world'])
  C=c['sourceCase'];yaw,pitch=np.deg2rad([C['yaw'],C['pitch']]);right=np.array([np.cos(yaw),0,-np.sin(yaw)]);toward=np.array([np.sin(yaw)*np.cos(pitch),np.sin(pitch),np.cos(yaw)*np.cos(pitch)]);up=np.cross(toward,right);W=W.astype(float)-np.array(rec[c['sourceFrame']]['actualCameraTarget'])
  S0=a.shape[0];span=C['span'];pos=np.column_stack([S0/2+W@right*(S0/span),S0/2-W@up*(S0/span),W@toward])
  T=pos[F];lo=T[:,:,:2].min(1);hi=T[:,:,:2].max(1);v1=T[:,1,:2]-T[:,0,:2];v2=T[:,2,:2]-T[:,0,:2];det=v1[:,0]*v2[:,1]-v1[:,1]*v2[:,0]
  elig=(np.abs(det)>1e-12)&((side==2)|((side==0)&(det<0))|((side==1)&(det>0)))
  for yy,xx in np.argwhere(np.any(a!=q,axis=2)):
   px=np.array([xx,yy]);cand=np.flatnonzero(elig&np.all(hi>=px,axis=1)&np.all(lo<=px+1,axis=1))
   best=None;all_witness=0;full=0
   for dx,dy in itertools.product((.1,.3,.5,.7,.9),repeat=2):
    xy=px+[dx,dy];v0=xy-T[cand,0,:2]
    uu=(v0[:,0]*v2[cand,1]-v0[:,1]*v2[cand,0])/det[cand];vv=(v1[cand,0]*v0[:,1]-v1[cand,1]*v0[:,0])/det[cand];ok=(uu>=0)&(vv>=0)&(uu+vv<=1)
    ix=cand[ok];dep=T[ix,0,2]+uu[ok]*(T[ix,1,2]-T[ix,0,2])+vv[ok]*(T[ix,2,2]-T[ix,0,2])
    if len(ix)<2:continue
    full+=1;nearest=dep.max();near=np.flatnonzero(nearest-dep<=2e-6)
    for j,k in itertools.combinations(near.tolist(),2):
     v,w=ix[j],ix[k]
     if node[v]!=node[w] or (i0[v]-i0[w])*(i1[v]-i1[w])>=0:continue
     all_witness+=1;gap=float(abs(dep[j]-dep[k])*1000)
     zz={'diagnosticSubpixelXY':[float(dx),float(dy)],'originalNodeID':int(node[v]),'originalFaceIDs':[int(i0[v]),int(i0[w])],'BFaceRows':[int(i1[v]),int(i1[w])],'physicalProjectedDepthGapMm':gap,'distanceFromNearestSourceDepthMm':float(max(nearest-dep[j],nearest-dep[k])*1000)}
     if best is None or gap<best['physicalProjectedDepthGapMm']:best=zz
   O.append({'role':role,'case':c['id'],'actualChangedPixelXY':[int(xx),int(yy)],'actualSourceRGBA':a[yy,xx].tolist(),'actualCandidateRGBA':q[yy,xx].tolist(),'actualMaxChannelDiff':int(np.abs(a[yy,xx].astype(int)-q[yy,xx].astype(int)).max()),'diagnosticSubpixelsWithAtLeastTwoOriginalFaceHits':full,'diagnosticSwappedNearSameOwnerPairCount':all_witness,'diagnosticBestOrderSensitiveNearTie':best})
print('actual changed pixels',len(O),'near source co-layer order-sensitive geometric proxy witnesses',sum(x['diagnosticBestOrderSensitiveNearTie']is not None for x in O))
dump(D/'pixel-witness.json',{'scope':'Post-result descriptive exact changed saved stock RGBA and source full saved world; fixed regular25 subpixel ray sites per changed pixel, same native original topology and candidate inverse order. A same-owner order-swapped pair within 2 micrometers of nearest geometric depth is an explanatory proxy; actual driver MSAA sites, depth surface quantization and shader raster execution unrecorded, no exact causal attribution or new render. No gate change.','actualResultSHA256':S(D/'result.json'),'actualOriginalChangedPixels':len(O),'actualRows':O,'diagnosticChangedPixelsWithOrderSwappedNearDepthPair':sum(x['diagnosticBestOrderSensitiveNearTie']is not None for x in O)})
