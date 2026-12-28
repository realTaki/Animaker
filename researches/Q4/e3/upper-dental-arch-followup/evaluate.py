"""Evaluate only after both final candidates and the training manifest are frozen."""
import json,argparse,importlib.util
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
from common import C,sha,dump,Raster,read_glb,vertex_normal
from source_observe import load_upper
from qualify import render,camera,topology
def load_gate(path):
 assert sha(path)==C['strict_gate_sha256']
 f=importlib.util.spec_from_file_location('gate',path);g=importlib.util.module_from_spec(f);f.loader.exec_module(g);return g
def sample(P,F,seed):
 g=np.random.default_rng(seed);T=P[F];area=np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)/2;tri=T[g.choice(len(T),C['sample_count'],p=area/area.sum())]
 a=g.random(C['sample_count']);b=g.random(C['sample_count']);flip=a+b>1;a[flip]=1-a[flip];b[flip]=1-b[flip]
 return tri[:,0]+(tri[:,1]-tri[:,0])*a[:,None]+(tri[:,2]-tri[:,0])*b[:,None]
def phys(P,F,N,gate):
 q=topology(P,F);D={}
 for i,t in enumerate(F):
  for a,b in zip(t,np.roll(t,-1)):D.setdefault(tuple(sorted((a,b))),[]).append(a<b)
 q['interiorOrientationErrors']=sum(len(x)==2 and x[0]==x[1] for x in D.values())
 q['unusedVertices']=len(P)-len(np.unique(F))
 q['strictCrossingPairs']=len(gate.exact(P*.001,F,np.ones(len(F),bool)))
 q['maxUnitNormalError']=float(np.max(np.abs(np.linalg.norm(N,axis=1)-1)))
 return q
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--train',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--raster',type=Path,required=True);p.add_argument('--gate',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists();fr=json.loads((a.fit/'freeze.json').read_text())
 assert fr['preregSha256']==sha(Path(__file__).parent/'code.sha256') and fr['observationManifestSha256']==sha(a.train/'observations.json') and fr['rasterBinarySha256']==sha(a.raster)
 for name,d in fr['candidateFiles'].items():assert sha(a.fit/name)==d
 assert json.loads((a.fit/'A-before-B.json').read_text())=={k:fr['candidateFiles'][k] for k in ('A.glb','A-controls.json')}
 a.out.mkdir(parents=True)
 gate=load_gate(a.gate);P,F=load_upper(a.source);sampleS=sample(P,F,C['source_sample_seed']);S=C['held_resolution'];r=Raster(a.raster)
 ref=[r(P,F,v,S) for v in C['held_views']]
 candidates={k:read_glb(a.fit/f'{k}.glb') for k in ('A','B')}
 result={'scope':'Single actual known-source isolated neutral upper dental arch; ideal true facet normals, not generated normals, per-tooth crowns, full mouth placement, native animation or new identity. Strict excludes shared-index neighbors, pure tangent and coplanar overlaps. Sampled NN RMS is approximate surface distance.',
         'source_sha256':C['source_sha256'],'freeze_sha256':sha(a.fit/'freeze.json'),'prereg_sha256':fr['preregSha256'],'held_views':C['held_views'],'source_topology':topology(P,F),'arms':{}}
 for tag,(Q,G,N) in candidates.items():
  qt=sample(Q,G,C['candidate_sample_seed']);d1=cKDTree(qt).query(sampleS)[0];d2=cKDTree(sampleS).query(qt)[0]
  rms=float(np.sqrt(.5*(np.mean(d1*d1)+np.mean(d2*d2))))
  rows=[]
  for v,(m,d,n,i) in zip(C['held_views'],ref):
   M,D,Nc,I=r(Q,G,v,S);common=m&M;assert common.any()
   depth=np.abs(d[common]-D[common]);angles=np.rad2deg(np.arccos(np.clip(np.sum(n[common]*Nc[common],axis=1),-1.,1.)))
   rows.append({'view':v,'sourcePixels':int(m.sum()),'candidatePixels':int(M.sum()),'sharedPixels':int(common.sum()),'IoU':float(common.sum()/(m|M).sum()),'sourceCoverage':float(common.sum()/m.sum()),'commonDepthMAEMm':float(depth.mean()),'commonDepthP95Mm':float(np.quantile(depth,.95)),'normalAngleMAEDeg':float(angles.mean()),'normalAngleP95Deg':float(np.quantile(angles,.95))})
  result['arms'][tag]={'physical':phys(Q,G,N,gate),'perView':rows,'means':{k:float(np.mean([r[k] for r in rows])) for k in ['IoU','sourceCoverage','commonDepthMAEMm','normalAngleMAEDeg']},'surfaceSampleSymmetricRMSMm':rms,'sourceToCandidateRMSEmm':float(np.sqrt(np.mean(d1*d1))),'candidateToSourceRMSEmm':float(np.sqrt(np.mean(d2*d2))),'controls':json.loads((a.fit/f'{tag}-controls.json').read_text())}
 A,B=result['arms']['A'],result['arms']['B'];am,bm=A['means'],B['means']
 def physical(q):
  return q['rawVertices']==225 and q['weldedVertices']==225 and q['triangles']==384 and q['euler']==1 and len(q['boundaryComponentVertexCounts'])==1 and q['boundariesCycles'] and q['nonmanifoldEdges']==q['interiorOrientationErrors']==q['degenerate']==q['strictCrossingPairs']==q['unusedVertices']==0 and q['maxUnitNormalError']<=1e-6
 gates=[physical(A['physical']) and physical(B['physical']),
        B['surfaceSampleSymmetricRMSMm']<=2,
        bm['commonDepthMAEMm']<=2,
        bm['IoU']>=.85 and min(x['IoU'] for x in B['perView'])>=.75,
        B['surfaceSampleSymmetricRMSMm']<=.85*A['surfaceSampleSymmetricRMSMm'],
        bm['commonDepthMAEMm']<=.85*am['commonDepthMAEMm'],
        bm['normalAngleMAEDeg']<=.85*am['normalAngleMAEDeg'] and bm['normalAngleMAEDeg']<=30 and bm['sourceCoverage']>=am['sourceCoverage']-.02,
        bm['IoU']>=am['IoU']-.02 and all(b['IoU']>=a['IoU']-.05 for a,b in zip(A['perView'],B['perView']))]
 result['gates']={f'G{i+1}':bool(x) for i,x in enumerate(gates)};result['numericPass']=all(gates)
 # Ordinary private real geometry render. Source diagnostic remains private.
 T=224;pad=50;W=T*3;H=6*(T+pad)+70;board=Image.new('RGB',(W,H),(28,34,43));dr=ImageDraw.Draw(board)
 font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',13);big=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',18)
 dr.text((8,9),'Held actual source / independent 384T contour / contour + known normals',font=big,fill='white')
 dr.text((8,33),'Fixed calibrated camera, physical geometry clay. All views kept.',font=font,fill='white')
 surfaces=[(P,F,vertex_normal(P,F),'Source')]+[(q,f,n,k) for k,(q,f,n) in candidates.items()]
 for j,v in enumerate(C['held_views']):
  y=70+j*(T+pad)
  for i,(q,f,n,label) in enumerate(surfaces):
   n=vertex_normal(q,f);uv=np.zeros((len(q),2));im,dd,owner=render([(q,n,f,uv,(221,217,209))],camera(*v,np.zeros(3),C['ortho_width_mm'],T),T,'clay')
   board.paste(im,(i*T,y+30))
   text=f'{label} yaw {v[0]} pitch {v[1]}'
   if i:rr=result['arms'][label]['perView'][j];text+=f" | IoU {rr['IoU']:.2f}"
   dr.text((i*T+5,y+8),text,font=font,fill='white')
 board.save(a.out/'private-held-geometry.jpg',quality=92)
 # Additional geometric wire for fixed representative held occlusal views; same actual geometry.
 board=Image.new('RGB',(W,2*(T+pad)+52),(28,34,43));dr=ImageDraw.Draw(board);dr.text((8,9),'Actual held occlusal geometry / wire | source vs A vs B',font=big,fill='white')
 for j,ii in enumerate([4,5]):
  v=C['held_views'][ii];y=52+j*(T+pad)
  for i,(q,f,n,label) in enumerate(surfaces):
   uv=np.zeros((len(q),2));im,dd,owner=render([(q,vertex_normal(q,f),f,uv,(221,217,209))],camera(*v,np.zeros(3),C['ortho_width_mm'],T),T,'wire');board.paste(im,(i*T,y+30));dr.text((i*T+5,y+8),f'{label} yaw {v[0]} pitch {v[1]}',font=font,fill='white')
 board.save(a.out/'private-held-wire.jpg',quality=92)
 # Metrics receipt excludes source vertex/index arrays and normal images. Controls are independently authored.
 result['privateBoardSha256']={p.name:sha(p) for p in a.out.glob('*.jpg')}
 dump(a.out/'result.json',result)
 for k,q in result['arms'].items():print(k,'RMS',q['surfaceSampleSymmetricRMSMm'],'means',q['means'],'strict',q['physical']['strictCrossingPairs'],'time',q['controls']['elapsedSeconds'])
 print('Gates',result['gates'],'result',sha(a.out/'result.json'))
if __name__=='__main__':main()
