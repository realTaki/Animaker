"""Actual same source-owner immutable physical identities for ordinary body,
garment and face only. Strict proper sampled crossings, not containment."""
from qualify import *
from importlib import import_module
gate=import_module('equivalent-batched-crossing')
q=json.loads((D/'source-qualification.json').read_text());z=np.load(D/'private-body-domain.npz')
dom={r['owner']:{k:z[r['private_token']+'_'+k]for k in ['first','ix','I']}for r in q['original_active_ordinary_body_face_owners']}
def physical_values(parts,reverse=False):
    assert set(parts)==set(dom);out={}
    for n,d in dom.items():
        p=parts[n];P=p.points[d['first']];F=d['I'][:,[0,2,1]]if reverse else d['I'];e=float(np.linalg.norm(p.points-P[d['ix']],axis=1).max()*1000);assert e<1e-6
        out[n]={'P':P,'F':F,'dup':e}
    return out
def exact(parts,reverse=False):
    x=physical_values(parts,reverse);names=list(x);allp={};test=[]
    for n,a in x.items():allp[n+' self']=gate.exact_batch(a['P'],a['F'],np.ones(len(a['F']),bool))
    for i,n in enumerate(names):
        a=x[n];T=a['P'][a['F']];lo,hi=T.min((0,1)),T.max((0,1))
        for k in names[i+1:]:
            b=x[k];Q=b['P'][b['F']]
            if (Q.max((0,1))<lo).any()or(Q.min((0,1))>hi).any():continue
            sa=((T.min(1)<=Q.max((0,1)))&(T.max(1)>=Q.min((0,1)))).all(1);sb=((Q.min(1)<=hi)&(Q.max(1)>=lo)).all(1)
            if not sa.any()or not sb.any():continue
            out=gate.cross_batch(a['P'],a['F'],b['P'],b['F'],selected_a=sa,selected_b=sb);allp[n+' x '+k]=out;test.append([n,k,int(sa.sum()),int(sb.sum())])
    return allp,{'actual_ordinary_body_face_owner_count':len(names),'actual_tested_cross_owner_pairs':test,'actual_max_deformation_compatible_duplicate_world_mm':max(a['dup']for a in x.values())}
