"""Actual source-only generic native coordinate schema qualification. No mirror
candidate, no fit, no actual held pose generated."""
from pathlib import Path
import sys,json,hashlib,time
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent;C=Path('ANIMAKE_LOCAL_PATHS/e91/p001');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
S=Path('ANIMAKE_LOCAL_PATHS/e91/p002');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
BODY=['head/0','eye.R/0','eye.L/0','mouth/0','sailor-blouse.woven-body/0','blouse.sleeve.R/0','blouse.sleeve.L/0','sleeve.cuff.R/0','sleeve.cuff.L/0','skirt.24-pleats.thick-hem/0','skirt.waistband/0','skin.shared-body-field/0','leg.shared-skin.R/0','leg.shared-skin.L/0','leg.shared-sock.R/0','leg.shared-sock.L/0','hand.shared.L/0','hand.shared.R/0']
DEV_CLIP='Look right and return';DEV=.25
HELD=[('Look right and return',.37),('Gentle wave and return',.31),('Gentle wave and return',.77),('Step in place and return',.43),('Finger flex and return',.59)]
def main():
 t=time.monotonic();assert sha(S)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476'
 g=PosedGLB(S);doc=g.doc;assert not doc.get('extensionsUsed')and not doc.get('extensionsRequired')and len(doc['scenes'])==1 and len(doc['skins'])==1
 assert len(g.nodes)==142 and len(set(g.shown))==123 and all('matrix'not in n and n.get('scale',[1,1,1])==[1,1,1]for n in g.nodes)
 assert all(set(g.nodes[i])=={'name'} for i in set(range(len(g.nodes)))-set(g.shown)) and set(doc['skins'][0]['joints'])<=set(g.shown) and all(ch['target']['node']in g.shown for a in doc['animations']for ch in a['channels'])
 active={};expected={}
 def field(i,kind,typ,component=5126):
    a=doc['accessors'][i];assert a['type']==typ and a['componentType']==component and 'sparse'not in a and not a.get('normalized',False)
    v=g.array(i);assert np.all(np.isfinite(v));active.setdefault(i,set()).add(kind);expected.setdefault(kind,set()).add(i)
 surfaces=list(g.surfaces());assert len(surfaces)==75
 seen=set();norms=[];morph=0
 for n,k,name,p in surfaces:
    assert k==0 and p.get('mode',4)==4 and 'indices'in p and not p.get('extensions');at=p['attributes'];assert set(at)<=set(['POSITION','NORMAL','TEXCOORD_0','JOINTS_0','WEIGHTS_0','COLOR_0'])
    assert set(['POSITION','NORMAL','TEXCOORD_0','JOINTS_0','WEIGHTS_0'])<=set(at)and 'skin'in g.nodes[n]
    field(at['POSITION'],'vec_reflect','VEC3');field(at['NORMAL'],'vec_reflect','VEC3')
    field(p['indices'],'index_reverse','SCALAR',5125)
    x=g.array(at['NORMAL']);norms.append(np.linalg.norm(x,axis=1))
    for k,a in p.get('attributes',{}).items():
        if k not in ['POSITION','NORMAL']:active.setdefault(a,set()).add('untouched')
    for v in p.get('targets',[]):
        assert set(v)<=set(['POSITION','NORMAL'])
        for k,a in v.items():field(a,'vec_reflect','VEC3');morph+=1
    if name in BODY:seen.add(name)
 assert seen==set(BODY)
 for skin in doc['skins']:field(skin['inverseBindMatrices'],'ibm_conjugate','MAT4')
 channel_types=Counter()
 for anim in doc['animations']:
    for ch in anim['channels']:
        k=ch['target']['path'];sam=anim['samplers'][ch['sampler']];assert sam.get('interpolation','LINEAR')=='LINEAR';active.setdefault(sam['input'],set()).add('untouched')
        channel_types[k]+=1
        if k=='rotation':field(sam['output'],'quat_conjugate','VEC4')
        elif k=='translation':field(sam['output'],'vec_reflect','VEC3')
        elif k=='weights':active.setdefault(sam['output'],set()).add('untouched')
        else:raise RuntimeError('unsupported native animated '+k)
 assert all(len(v)==1 for v in active.values())
 p=g.world();det=[float(np.linalg.det(w[:3,:3]))for w in p.values()];assert min(det)>.9999 and max(det)<1.0001
 # Source-only exact finite actual native dev pose and body scope physical identity.
 actual_body={p.name:p for p in g.parts(only=BODY,clip=DEV_CLIP,time=DEV*g.clip_length(DEV_CLIP))};assert set(actual_body)==set(BODY)
 private={};body=[]
 for n,k,name,pr in surfaces:
    if name not in BODY:continue
    a=pr['attributes'];P=g.array(a['POSITION']);F=g.triangles(name,pr);J=g.array(a['JOINTS_0']).astype(int);W=g.array(a['WEIGHTS_0']);skin=g.doc['skins'][g.nodes[n]['skin']];Q=np.zeros((len(P),len(skin['joints'])))
    for j in range(J.shape[1]):np.add.at(Q,(np.arange(len(P)),J[:,j]),W[:,j])
    Q/=Q.sum(1,keepdims=True)
    K=np.hstack([P,Q]+[g.array(v['POSITION'])for v in pr.get('targets',[])if 'POSITION'in v]);_,first,ix=np.unique(K,axis=0,return_index=True,return_inverse=True)
    I=ix[F];pos=actual_body[name].points;err=float(np.linalg.norm(pos-pos[first][ix],axis=1).max()*1000);assert err<1e-6
    token=f'o{len(body)+1}';body.append({'owner':name,'node':n,'original_raw_V':len(P),'original_T':len(F),'physical_weld_V':len(first),'actual_source_dev_duplicate_max_mm':err,'private_token':token})
    for key,x in [('I',I),('first',first),('ix',ix)]:private[token+'_'+key]=x
 np.savez_compressed(D/'private-body-domain.npz',**private)
 out={'scope':'Actual original native Manju source, generic coordinate schema qualification only. Entire source native assets/rig/ordinary scene are immutable original; candidate A/B later generic coordinate change as whole. Physical/numeric specific evaluation ordinary body/garment/face domains only. No asset reconstruction, symmetry/art, no source motion edit. No actual candidate or held source pose generated.',
 'source_sha256':sha(S),'original_nodes':len(g.nodes),'original_scene_active_nodes':len(set(g.shown)),'original_inert_unshown_name_only_nodes':len(g.nodes)-len(set(g.shown)),'original_owner_count':len(surfaces),'original_skin_count':len(doc['skins']),'original_clip_count':len(doc['animations']),'source_skin_native_joints':len(doc['skins'][0]['joints']),'original_all_native_world_det_range':[min(det),max(det)],'active_native_transform_accessors_by_kind':{k:len(v)for k,v in expected.items()},'active_roles_conflict_count':sum(len(x)>1 for x in active.values()),'source_native_channel_paths':dict(channel_types),'source_native_morph_reflected_fields':morph,'source_all_active_normal_lengths_range':[float(min(x.min()for x in norms)),float(max(x.max()for x in norms))],'original_active_ordinary_body_face_owners':body,'ordinary_body_native_dev_clip':DEV_CLIP,'ordinary_body_native_dev_phase':DEV,'actual_new_held_source_phases_unread':HELD,'private_body_domain_sha256':sha(D/'private-body-domain.npz'),'elapsed_s':time.monotonic()-t,'qualification':True}
 (D/'source-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
