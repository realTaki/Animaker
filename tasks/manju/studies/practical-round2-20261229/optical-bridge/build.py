"""Single actual Manju prior optical band prototype, append-only standard GLB."""
import sys,json,hashlib,struct,copy
from pathlib import Path
import numpy as np
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R))
from base.qa.posed_glb import PosedGLB
P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(P)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476'
RINGS=json.loads((D/'private-native-rings.json').read_text());pre=json.loads((D/'preflight.json').read_text());assert pre['source_sha256']==sha(P)
raw=P.read_bytes(); magic,version,length=struct.unpack_from('<4sII',raw);assert magic==b'glTF'and version==2 and length==len(raw)
jl,kind=struct.unpack_from('<II',raw,12);assert kind==0x4e4f534a;j=json.loads(raw[20:20+jl]);oldj=copy.deepcopy(j)
off=20+jl;bl,bk=struct.unpack_from('<II',raw,off);assert bk==0x004e4942 and off+8+bl==len(raw)
bin0=raw[off+8:];buf=bytearray(bin0);A=PosedGLB(P);sur={n:(i,k,p)for i,k,n,p in A.surfaces()}
h_node,h_k,hp=sur['head/0'];headP=A.array(hp['attributes']['POSITION']);headJ=A.array(hp['attributes']['JOINTS_0']);headW=A.array(hp['attributes']['WEIGHTS_0'])
def append(a,old,is_pos):
    assert a.dtype==np.dtype('<f4') and a.ndim==2 and a.shape[1]==3
    while len(buf)%4:buf.append(0)
    offset=len(buf);payload=a.tobytes();buf.extend(payload)
    vi=len(j['bufferViews']);j['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':len(payload),'target':34962})
    ac=copy.deepcopy(j['accessors'][old]);ac['bufferView']=vi;ac['byteOffset']=0
    if is_pos:ac['min']=a.min(0).tolist();ac['max']=a.max(0).tolist()
    else:ac.pop('min',None);ac.pop('max',None)
    ai=len(j['accessors']);j['accessors'].append(ac);return ai
def norms(x,f):
    z=x[f].astype(float);N=np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0]);out=np.zeros_like(x,dtype=float)
    for k in range(3):np.add.at(out,f[:,k],N)
    length=np.linalg.norm(out,axis=1);assert np.all(length>1e-15)
    return out/length[:,None]
allrows={}
for side in ('R','L'):
    n,k,p=sur[f'eye.{side}/0'];at=p['attributes'];rawP=A.array(at['POSITION']);rawN=A.array(at['NORMAL']);F=A.triangles(f'eye.{side}/0',p)
    rawJ=A.array(at['JOINTS_0']);rawW=A.array(at['WEIGHTS_0']);mp=RINGS[side];rows={int(r):np.array(ids,int)for r,ids in mp['eye_raw_rows'].items()};hs=np.array(mp['skin_raw_ids'],int)
    assert all(len(x)==36 for x in rows.values()) and len(hs)==36
    assert np.array_equal(rawJ[rows[6]],headJ[hs]) and np.array_equal(rawW[rows[6]],headW[hs])
    a=rawP[rows[4]].astype(float);m=rawP[rows[5]].astype(float);c=rawP[rows[6]].astype(float);b=headP[hs].astype(float)
    axes=np.asarray(mp['axis_rows'],float);normal=np.cross(axes[0],axes[1]);normal/=np.linalg.norm(normal)
    # Only original local section-normal curvature is retained; projected new intermediate row is exact paired midpoint.
    residual=np.sum((m-(a+c)/2)*normal,axis=1)
    mid=(a+b)/2+residual[:,None]*normal
    q=rawP.copy().astype('<f4');q[rows[5]]=mid.astype('<f4');q[rows[6]]=headP[hs]
    nrm=rawN.copy().astype('<f4');changeN=np.r_[rows[4],rows[5],rows[6]]
    computed=norms(q,F);nrm[changeN]=computed[changeN].astype('<f4')
    assert np.array_equal(q[rows[6]],headP[hs])
    untouched=np.r_[mp['eye_center_raw_id'],*(rows[k]for k in [1,2,3,4])]
    assert np.array_equal(q[untouched],rawP[untouched])
    oldat=j['meshes'][j['nodes'][n]['mesh']]['primitives'][k]['attributes']
    assert oldat==at
    oldat['POSITION']=append(q,at['POSITION'],True)
    oldat['NORMAL']=append(nrm,at['NORMAL'],False)
    # Actual raw optic face chart orientation and normal change, shape guard independent from render.
    tri=q[F].astype(float);oldtri=rawP[F].astype(float)
    N=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);ON=np.cross(oldtri[:,1]-oldtri[:,0],oldtri[:,2]-oldtri[:,0])
    ar=np.linalg.norm(N,axis=1);oar=np.linalg.norm(ON,axis=1)
    dot=np.sum(N*ON,axis=1)/(np.maximum(ar*oar,1e-30));area=ar/oar
    chart_sign=N@normal;oldsign=ON@normal
    moved=np.linalg.norm(q-rawP,axis=1)*1000
    allrows[side]={'raw_unchanged_P_count':int((moved==0).sum()),'modified_P_count':int((moved!=0).sum()),'outer_R5_max_mm':float(moved[rows[5]].max()),'outer_R6_max_mm':float(moved[rows[6]].max()),'old_section_normal_residual_mm_minmax':[float(residual.min()*1000),float(residual.max()*1000)],'preserved_inner_P_count':len(untouched),'actual_normal_changed_rows':int(np.any(nrm!=rawN,axis=1).sum()),'min_new_old_facet_dot':float(dot.min()),'min_area_ratio':float(area.min()),'chart_orientation_flips':int((chart_sign*oldsign<=0).sum()),'degenerate_triangle_count':int((ar<=1e-12).sum()),'minimum_area2_m2':float(ar.min()),'raw_shared_skin_rim_exact':bool(np.array_equal(q[rows[6]],headP[hs]))}
j['buffers'][0]['byteLength']=len(buf)
js=json.dumps(j,separators=(',',':'),ensure_ascii=False).encode();js+=b' '*((-len(js))%4)
buf.extend(b'\0'*((-len(buf))%4));total=12+8+len(js)+8+len(buf)
out=struct.pack('<4sII',b'glTF',2,total)+struct.pack('<II',len(js),0x4e4f534a)+js+struct.pack('<II',len(buf),0x004e4942)+bytes(buf)
dest=D/'candidate.glb';dest.write_bytes(out)
(D/'build-receipt.json').write_text(json.dumps({'source_sha256':sha(P),'candidate_sha256':sha(dest),'original_bin_prefix_exact':bytes(buf[:len(bin0)])==bin0,'only_optic_P_N_appended':True,'method': 'existing R4 and exact skin R6, midpoint R5 with original chart-normal residual','eyes':allrows},indent=2)+'\n')
print(json.dumps(allrows,indent=2))
