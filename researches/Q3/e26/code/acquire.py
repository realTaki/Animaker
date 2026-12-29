"""Real registered source-only rows: 0/90 silhouette edge supports and -135 visible depth samples."""
import os
from pathlib import Path
import json,sys,hashlib,time
import numpy as np
D=Path(__file__).parent;W=Path(os.environ['ANIMAKE_E23_WORK']);R=Path(os.environ['ANIMAKE_REPO']);sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster
from strict_crossing_gate import exact
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def subset(P,I):
 u=np.unique(I);return P[u],np.searchsorted(u,I)
def main():
 st=time.monotonic()
 assert sha(D/'protocol.md')=='3db733be6db72929b929151af0d2769a05c0445daac5f82878dabb1e5e5fad0f'
 assert sha(W/'observations/controls.json')=='62c802b35bc3f6c1cb4bc04c8f4c1411c4c2faefc2010bc844e0bb6c4f059f04'
 assert sha(W/'private-truth/source-native.npz')=='e312d0d100be4f97f7fb31bfda3d4a01f5c188fffb41a8bfc910d778a9c5eb76'
 assert sha(os.environ['ANIMAKE_AKANE_PATCH'])=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36'
 old=json.loads((W/'acquisition-receipt.json').read_text());assert old['sourceActualSHA']=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
 obs=json.loads((W/'observations/controls.json').read_text());a=next(x for x in obs['lockObservations']if x['name']=='hair-18');lab=obs['sourceLabels'].index('hair-18')+1
 z=np.load(W/'private-truth/source-native.npz');P0,I0,L0=[z[k]for k in ('P','I','labels')];sel=L0==lab;P,I=subset(P0,I0[sel]);assert (len(P),len(I))==(163,322) and len(exact(P.astype(float),I,np.ones(len(I),bool)))==0
 ctx,TI=subset(P0,I0[~sel]);LL=L0[~sel];ids=np.flatnonzero(~sel)
 C=a['cameras'][0];ca=[Camera(C['target_m'],C['picture_height_m'],y,0,(512,512))for y in (0,90,-135)]
 assert ca[0].describe()==C
 MS=[];Z=[]
 for c in ca:
  h,b,d=raster(c(P),I,c.size,one_sided=False);MS.append(h>=0);Z.append(d)
 rows=[43,85,128,170,213,255,298,340,383,425,468];assert [b['row']for b in a['rowPairs']]==rows
 M=ca[0].span*1000/512;out=[];allq=True
 for k,r in enumerate(rows):
  edge=[];runs=[];data=[];viewP=[]
  for j,c in enumerate(ca):
   x=np.flatnonzero(MS[j][r]);assert len(x)>0
   ep=(np.array([x[0],x[-1]+1])-256)*M+np.dot(c.axes[0],c.target)*1000
   # absolute support along camera right vector
   edge.append(ep.tolist());runs.append(int(1+np.sum(np.diff(x)>1)));viewP.append(x)
  sup=[edge[0][0],edge[0][1],-edge[1][1],-edge[1][0],edge[2][0],edge[2][1]]
  center=[.5*(sup[0]+sup[1]),.5*(sup[2]+sup[3])]
  yy=ca[0].target[1]*1000+(256-r-.5)*M
  entry={'row':r,'yMm':float(yy),'normalizedT':float((r-43)/425),'orthoSupportXZMm':sup[:4],'observedXZBboxCenterMm':center,'runCounts':runs[:2] if k in (0,10)else runs,'qualified':runs[0]==runs[1]==1}
  if k not in (0,10):
   x=viewP[2];ss=np.rint(np.linspace(x[0]+.05*(len(x)-1),x[-1]-.05*(len(x)-1),17)).astype(int)
   good=bool(len(x)>=21 and len(set(ss.tolist()))==17 and np.isin(ss,x).all() and np.isfinite(Z[2][r,ss]).all() and runs[2]==1)
   u=(ss+.5-256)*M+np.dot(ca[2].axes[0],ca[2].target)*1000
   vv=Z[2][r,ss]*1000+np.dot(ca[2].axes[2],ca[2].target)*1000
   right=ca[2].axes[0][[0,2]];back=ca[2].axes[2][[0,2]];world=u[:,None]*right+vv[:,None]*back
   chord=world[-1]-world[0];w=float(np.linalg.norm(chord));un=chord/max(w,1e-30);vn=np.array([-un[1],un[0]]);dot=float(vn@back);sign=1 if dot>=0 else-1
   good=bool(good and w>=2 and abs(dot)>=.35)
   entry.update({'thirdSupportUMm':edge[2],'thirdVisibleSamplesU_NMm':np.c_[u,vv].tolist(),'thirdSampleColumns':ss.tolist(),'observedChordEndpointsXZMm':[world[0].tolist(),world[-1].tolist()],'observedChordLengthMm':w,'observedInitialThetaRad':float(np.arctan2(un[1],un[0])),'vSignTowardCamera':sign,'faceDotAbs':abs(dot),'projectedRunWidthPx':len(x),'qualified':bool(entry['qualified']and good)})
  allq=allq and entry['qualified'];out.append(entry)
  print(r,entry['qualified'],entry.get('observedChordLengthMm'),entry.get('faceDotAbs'),flush=True)
 O=D/'observations';K=D/'private-truth'
 O.mkdir(mode=0o700);K.mkdir(mode=0o700)
 np.savez(K/'actual-selected-native.npz',P=P,I=I,sourceTriangleIDs=np.flatnonzero(sel))
 np.savez(K/'fixed-native-context.npz',P=ctx,I=TI,labels=LL,sourceTriangleIDs=ids)
 rec={'sourceActualNativeSHA':old['sourceActualSHA'],'sourcePriorNativeNPZSHA':sha(W/'private-truth/source-native.npz'),'selectedLabel':'hair-18','labelID':int(lab),'labelNames':obs['sourceLabels'],'originalNativeV':len(P),'originalNativeT':len(I),'sourceClosedStrictSelf':0,'sourceCameras':[c.describe()for c in ca],'actualTrainRows':rows,'heldSpatialBands':[[179,204],[307,331]],'heldSpatialRows':[180,192,204,308,319,330],'observedRows':out,'qualified':bool(allq),'privateNativeTruthSHA':sha(K/'actual-selected-native.npz'),'privateFixedHostSHA':sha(K/'fixed-native-context.npz'),'elapsedAcquisitionSeconds':time.monotonic()-st}
 save(D/'acquisition-receipt.json',rec)
 save(O/'observed-rows.json',{k:rec[k]for k in ('selectedLabel','sourceCameras','actualTrainRows','observedRows','qualified')})
 print('qual',allq,'actual time',rec['elapsedAcquisitionSeconds'],flush=True)
if __name__=='__main__':main()
