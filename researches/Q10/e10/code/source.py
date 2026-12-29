"""Exact external Sick FBX, original main skin connectivity, explicit stored sparse shape access."""
from pathlib import Path
import json,hashlib,struct,sys,zipfile,collections
import numpy as np
ROOT=Path(__file__).resolve().parent;REPO=Path(__import__('os').environ['ANIMAKE_E10_REPO']);sys.path[:0]=[str(REPO/'researches/Q2/e18/code'),str(REPO/'base/qa')]
from donor_probe import FBX,mesh_data,components,text,properties
from scipy.spatial.transform import Rotation
ZIP=Path(__import__('os').environ['ANIMAKE_E10_SOURCE_ZIP']);ZPIN='6748f6429066febdb889021279dd23df7208e83c905dc027c4d9fb43fc28fab8';FPIN='320ed1613cef3ff2aba3445ece04839eb4ff9d210a00071d13f809d795a2c074';KEYS=('vrc_aa','vrc_blink','Option_Jaw_Long');DEV='Option_Contour_Wide';
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hasharr(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def unit(a):
    d=np.linalg.norm(a,axis=-1,keepdims=True);return np.divide(a,d,out=np.zeros_like(a),where=d>1e-12)

def raw_source():
    assert sha(ZIP)==ZPIN
    with zipfile.ZipFile(ZIP)as z:
        names=[p for p in z.namelist()if p.endswith('/Sick.fbx')];assert len(names)==1;r=z.read(names[0]);assert hashlib.sha256(r).hexdigest()==FPIN
    return r

def topology(raw):
    d=mesh_data(raw)['Body'];c=components(d['P'],d['F'])[0];ids=c['rawVIndices'];sel=np.isin(d['T'],ids).all(1);I0=d['T'][sel];F=np.searchsorted(ids,I0);P=d['P'][ids];N0=unit(d['TN'][sel]);UV=d['TU'][sel];assert len(P)==1695 and len(F)==3306 and c['boundaryEdges']==84 and np.isfinite(P).all()and np.isfinite(N0).all()and np.isfinite(UV).all();assert np.array_equal(ids[F],I0)
    shape={k:np.asarray(d['shapes'][k][ids],float)for k in KEYS};return P,F,N0,UV,ids,shape,c

def shape_normal_deltas(raw,requested):
    """Explicit caller roster only. Sparse FBX Shape.Normals raw vector deltas, not geometry recomputation."""
    f=FBX(raw);objs={x.props[0]:x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};inc=collections.defaultdict(list);out=collections.defaultdict(list)
    for n in f.tree('Connections').kids:
        if n.name=='C' and len(n.props)>=3 and all(isinstance(x,int)for x in n.props[1:3]):a,b=n.props[1:3];inc[b].append(a);out[a].append(b)
    def children(k,typ,sub=None):return [objs[i]for i in inc[k]if i in objs and objs[i].name==typ and(sub is None or text(objs[i].props[2])==sub)]
    acc={};info={}
    for i,g in objs.items():
        if g.name!='Geometry'or text(g.props[2])!='Mesh':continue
        m=[objs[k]for k in out[i]if k in objs and objs[k].name=='Model'][0]
        if text(m.props[1])!='Body':continue
        prop=properties(m);R=Rotation.from_euler('xyz',prop.get('Lcl Rotation',[0,0,0]),degrees=True);S=np.asarray(prop.get('Lcl Scaling',[1,1,1]));assert np.allclose(R.as_matrix(),np.eye(3),atol=1e-12)and np.array_equal(S,np.ones(3));nw=g.first('LayerElementNormal');assert text(nw.value('MappingInformationType'))=='ByPolygonVertex';V=len(g.value('Vertices'))//3
        for b in children(i,'Deformer','BlendShape'):
            for c in children(b.props[0],'Deformer','BlendShapeChannel'):
                k=text(c.props[1]);
                if k not in requested:continue
                ss=children(c.props[0],'Geometry','Shape');assert len(ss)==1
                s=ss[0];ids=np.asarray(s.value('Indexes'),int);x=np.asarray(s.value('Normals'),float).reshape(-1,3);assert x.shape==(len(ids),3) and len(np.unique(ids))==len(ids) and ids.min()>=0 and ids.max()<V and np.isfinite(x).all();a=np.zeros((V,3));a[ids]=R.apply(x/S);acc[k]=a;info[k]={'sparseStoredRows':len(ids),'storedPDeltaRows':len(s.value('Vertices'))//3,'normalMappingOnDisk':'sparse raw Body vertex IDs; neutral per polygon corner indexed normal table','originalShapeNodeName':text(s.props[1])}
    assert set(acc)==set(requested);return acc,info

def geometric_normals(P,F):
    r=P[F];c=np.cross(r[:,1]-r[:,0],r[:,2]-r[:,0]);v=np.zeros_like(P)
    for j in range(3):np.add.at(v,F[:,j],c)
    return unit(v),np.linalg.norm(v,axis=1),c
