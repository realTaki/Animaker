"""Actual native paired-wall grid from exact original Willow. No generated geometry."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
from glb import GLB,S,SOURCE
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
SRC=Path(SOURCE['Willow']['path']);SH=SOURCE['Willow']['sha256'];N=35;M=32;W=N+1;K=(M+1)*W;Q=N*M;T=2*Q
NAMES=('Open mantle panel l/0','Open mantle panel r/0')
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def get_source():
 assert S(SRC)==SH;return GLB(SRC),PosedGLB(SRC)
def quad_ids():
 a=(np.arange(M)[:,None]*W+np.arange(N)[None,:]).ravel();return np.stack([a,a+1,a+W,a+W+1],1)
def fronts(which):
 q=quad_ids();a=q[:,[0,1,2,1,3,2]].reshape(Q,2,3);b=q[:,[0,1,3,0,3,2]].reshape(Q,2,3)
 x=np.where(np.array(which,bool).reshape(Q,1,1),b,a)
 return x.reshape(T,3)
def part(g,p,name):
 ns=[i for i,x in enumerate(g.doc['nodes'])if x.get('name')==name[:-2]];assert len(ns)==1;n=ns[0];node=g.doc['nodes'][n];m=node['mesh'];pr=g.doc['meshes'][m]['primitives'][0]
 assert not pr.get('targets')and set(pr['attributes'])=={'POSITION','NORMAL','JOINTS_0','WEIGHTS_0'}
 raw={k:g.array(v)for k,v in pr['attributes'].items()};F=g.array(pr['indices']).astype(int).reshape(-1,3);P=p.parts(only=[name])[0].points;assert len(P)==len(raw['POSITION'])
 assert len(P)==2652 and len(F)==4748 and pr['extras']['outerCount']==T*3
 skin=g.doc['skins'][node['skin']];Wg=np.zeros((len(P),len(skin['joints'])),float);np.add.at(Wg,(np.arange(len(P))[:,None],raw['JOINTS_0']),raw['WEIGHTS_0'])
 return {'node':n,'mesh':m,'primitive':pr,'raw':raw,'P':P,'F':F,'globalW':Wg,'skin':skin,'actualSkinIndex':node['skin'],'inverseBindRawSHA256':digest(g.array(skin['inverseBindMatrices']))}
def exact_weld(P,F):
 q,first,inv=np.unique(P,axis=0,return_index=True,return_inverse=True);f=inv[F]
 e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);s=np.sort(e,axis=1);edges,i,c=np.unique(s,axis=0,return_inverse=True,return_counts=True);bal=np.bincount(i,weights=np.sign(e[:,1]-e[:,0]),minlength=len(edges));d=(f[:,0]==f[:,1])|(f[:,1]==f[:,2])|(f[:,0]==f[:,2])
 return {'V':len(q),'E':len(edges),'T':len(F),'Euler':len(q)-len(edges)+len(F),'boundaryEdges':int(np.sum(c==1)),'nonmanifoldEdges':int(np.sum(c>2)),'unbalancedHalfEdges':int(np.sum(bal!=0)),'indexDegenerateFaces':int(d.sum())},first,inv
def states(p,roster):
 for c in roster:yield c,{z.name:z for z in p.parts(clip=c['clip'],time=c['time'])}
def native_source_qualify(z):
 P,F,raw=z['P'],z['F'],z['raw'];a=fronts(np.zeros(Q,bool))
 assert np.array_equal(F[:T],a)and np.array_equal(F[T:2*T],a[:,[0,2,1]]+K)
 # Original raw duplicate groups must be exact in position/global weights; rim
 # duplicate raw rows actually re-use the native wall corner coordinates.
 topo,first,inv=exact_weld(raw['POSITION'],F);assert topo['boundaryEdges']==topo['nonmanifoldEdges']==topo['unbalancedHalfEdges']==topo['indexDegenerateFaces']==0 and topo['Euler']==2
 assert np.array_equal(raw['POSITION'],raw['POSITION'][first][inv]) and np.array_equal(z['globalW'],z['globalW'][first][inv]);assert np.array_equal(P,P[first][inv])
 assert all(k<2*K for k in first[inv[2*K:]])
 # True rectangular outer and inner paired vertex records, not a reconstructed surface.
 gap=P[:K]-P[K:2*K];w=np.abs(z['globalW'][:K]-z['globalW'][K:2*K]).sum(1)
 return {'nodeIndex':z['node'],'meshIndex':z['mesh'],'nativeRawVertices':len(P),'physicalWelded':topo,'actualOuterTriangles':T,'actualInnerTriangles':T,'actualFixedRimTriangles':len(F)-2*T,'gridShape':[M+1,N+1],'actualRawDuplicatePosGlobalWeightExact':True,'actualAllRestWorldDuplicateExact':True,'actualOriginalBackWallOppositeMatchedDiagonal':True,'actualOriginalNativeIndexSHA256':digest(F.astype('<i8')),'sourceRimTriangleSHA256':digest(F[2*T:].astype('<i8')),'actualNativeRestGapMmPercentiles':(np.percentile(np.linalg.norm(gap,axis=1),[0,5,50,95,100])*1000).tolist(),'actualGlobalSkinL1PairedDifferencePercentiles':np.percentile(w,[0,50,95,100]).tolist(),'rawAttributes':list(raw)}
def cell_measures(P,F):
 """Native same quad IDs per wall, fixed opposite topology, actual posed P."""
 assert P.shape==(2652,3) and F.shape==(4748,3)
 walls=[];gap=P[:K]-P[K:2*K]
 for wall in (0,1):
    face=F[wall*T:(wall+1)*T].reshape(Q,2,3);t=P[face];e=t[:,:,1]-t[:,:,0];d=t[:,:,2]-t[:,:,0]
    normal=np.cross(e,d);length=np.linalg.norm(normal,axis=2);unit=normal/np.maximum(length[:,:,None],1e-30)
    qual=2*np.sqrt(3)*length/(np.sum(e*e,axis=2)+np.sum(d*d,axis=2)+np.sum((e-d)**2,axis=2))
    turn=np.degrees(np.arccos(np.clip(np.sum(unit[:,0]*unit[:,1],axis=1),-1.,1.)))
    vec=gap[face-wall*K].mean(axis=2)*(1 if wall==0 else -1);ln=np.linalg.norm(vec,axis=2);signed=(vec*unit).sum(2);cos=signed/np.maximum(ln,1e-30)
    walls.append({'q':qual,'turn':turn,'cos':cos,'signed':signed,'area2':length})
 return {k:np.stack([x[k]for x in walls])for k in walls[0]}
def smry(P,F):
 a=cell_measures(P,F);gap=np.linalg.norm(P[:K]-P[K:2*K],axis=1)
 return {'nativePairedVertexGapMmPercentiles':(np.percentile(gap,[0,5,50,95,100])*1000).tolist(),'nativeWithinCellHingeDegreesP95Max':[float(np.percentile(a['turn'],95)),float(a['turn'].max())],'nativeWallCellsHingeOver30Deg':int((a['turn']>30).sum()),'nativeAllWallTriangleQualityP05Min':[float(np.percentile(a['q'],5)),float(a['q'].min())],'nativeNegativeGapFacingFaces':int((a['signed']<=0).sum()),'nativeMinSignedGapFacingMm':float(a['signed'].min()*1000),'nativeMinimumTriangleAreaMm2':float(a['area2'].min()*500000)}
