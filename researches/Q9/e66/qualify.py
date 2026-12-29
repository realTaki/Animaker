"""Source-only E66 qualification. No helper candidate; native source known motion control."""
import json,hashlib,sys,time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB,node_matrix
SRC=Path('${ANIMAKE_SIROINO_ORIGINAL_BUDGET_STUDY}/PC-original-copy.glb')
MOT=Path('${ANIMAKE_Q9_E38_ORIGINAL_STUDY}/private-T-full8.glb')
NP=Path('${ANIMAKE_SIROINO_ORIGINAL_BUDGET_STUDY}/PC-source-private.npz')
SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
CLIP='Mapped_Pilot_Guard'
LEVELS=(.25,.40,.55,.70,.85)
DEV=(.10,.25,.40,.55,.70,.85,.98)
HELD=(.19,.34,.48,.64,.76,.91)
EXPECTED_SRC='00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029'
def q(node):return Rotation.from_quat(node.get('rotation',[0,0,0,1]))
def unit(a):
    n=np.linalg.norm(a);assert n>1e-8;return a/n
class Source:
 def __init__(self):
    assert SHA(SRC)==EXPECTED_SRC
    self.g=PosedGLB(SRC);self.m=PosedGLB(MOT)
    self.name={n['name']:i for i,n in enumerate(self.g.nodes)if 'name' in n};self.mn={n['name']:i for i,n in enumerate(self.m.nodes)if 'name' in n}
    n,k,name,p=next(self.g.surfaces());self.n=n;self.part=p;self.at=p['attributes'];self.Fraw=self.g.triangles(name,p);self.Praw=self.g.parts()[0].points
    self.sid=self.g.array(self.at['_SOURCE_VERTEX_ID']).ravel().astype(int);_,self.ix=np.unique(self.sid,return_index=True);assert len(self.ix)==8421 and np.array_equal(self.sid[self.ix],np.arange(8421))
    self.F=self.sid[self.Fraw];self.P=self.Praw[self.ix]
    self.W=self.g.array(self.at['WEIGHTS_0']);self.W=self.W/self.W.sum(1,keepdims=True)
    self.J=self.g.array(self.at['JOINTS_0']).astype(int);self.skin=self.g.doc['skins'][0];self.joints=self.skin['joints']
    self.h=self.name['LowerArm_Twist_R'];self.r=self.name['LowerArm_R'];self.w=self.name['Hand_R'];self.hj=self.joints.index(self.h)
    assert self.g.parent[self.h]==self.r==self.g.parent[self.w] and not self.g.nodes[self.h].get('children')
    self.hw=np.sum(np.where(self.J==self.hj,self.W,0),1);self.world=self.g.world()
    self.origin=self.world[self.r][:3,3];self.axis=unit(self.world[self.w][:3,3]-self.origin);self.length=np.linalg.norm(self.world[self.w][:3,3]-self.origin)
    self.localaxis=unit(np.linalg.solve(self.world[self.r][:3,:3],self.axis))
    self.tracks={self.m.nodes[c['target']['node']]['name']:c for c in self.m.clip(CLIP)['channels']}
    self.duration=self.m.clip_length(CLIP);self.keys=self.m.clip_keys(CLIP)
    assert len(self.tracks)==38 and all(c['target']['path']=='rotation'for c in self.tracks.values())
    self.bind_angular={};self.axis_angular={}
    mw=self.m.world()
    for name,c in self.tracks.items():
       i=self.name[name];j=self.mn[name]
       assert self.g.nodes[self.g.parent[i]]['name']==self.m.nodes[self.m.parent[j]]['name'] if i in self.g.parent else j not in self.m.parent
       self.bind_angular[name]=float((q(self.g.nodes[i]).inv()*q(self.m.nodes[j])).magnitude()*180/np.pi)
    sa=unit(np.linalg.solve(mw[self.mn['LowerArm_R']][:3,:3],mw[self.mn['Hand_R']][:3,3]-mw[self.mn['LowerArm_R']][:3,3]))
    self.sourceaxis=sa;self.axis_diff=float(np.degrees(np.arccos(np.clip(sa@self.localaxis,-1,1))))
 def moves(self,t):
    s=self.m._at_time(CLIP,float(t));out={}
    for name,c in self.tracks.items():
       j=c['target']['node'];i=self.name[name]
       # Same original author rig local frames; preserve actual PC rest by local delta.
       out[i,'rotation']=(q(self.g.nodes[i])*q(self.m.nodes[j]).inv()*Rotation.from_quat(s[j,'rotation'])).as_quat()
    return out
 def twist(self,m):
    d=(Rotation.from_quat(m[self.w,'rotation'])*q(self.g.nodes[self.w]).inv()).as_quat()
    a=float(d[:3]@self.localaxis);angle=2*np.arctan2(a,d[3]);return float((angle+np.pi)%(2*np.pi)-np.pi),float(np.hypot(a,d[3]))
 def posed(self,m):
    place=self.g.world(moved=m)
    raw=self.g._skinned(self.g.nodes[self.n],self.at,self.g.array(self.at['POSITION']),place)
    axis=unit(place[self.w][:3,3]-place[self.r][:3,3]);return raw,axis
 def loop(self,lev):
    d=(self.P-self.origin)@self.axis-lev*self.length
    assert np.min(np.abs(d))>1e-10
    edges={};adj=defaultdict(list);faces={}
    for fi,tri in enumerate(self.F):
       hits=[]
       for a,b in zip(tri,np.roll(tri,-1)):
          if d[a]*d[b]>=0:continue
          k=tuple(sorted((int(a),int(b))));a,b=k;alpha=float(-d[a]/(d[b]-d[a]))
          edges[k]=alpha;hits.append(k)
       if not hits:continue
       assert len(hits)==2
       a,b=hits;adj[a].append(b);adj[b].append(a);faces[frozenset(hits)]=fi
    if not adj:return [],{}
    components=[];unknown=set(adj)
    while unknown:
       start=min(unknown);todo=[start];c=set()
       while todo:
          a=todo.pop()
          if a in c:continue
          c.add(a);todo.extend(adj[a])
       unknown-=c;components.append(c)
    # Actual forearm cross-plane can intersect other body (fingers); choose loop containing longest true proximity to anatomical forearm axis, not pose metrics.
    out=[];info=[]
    for comp in components:
       C=np.array(sorted(comp));t=np.array([edges[tuple(e)]for e in C]);p=self.P[C[:,0]]*(1-t[:,None])+self.P[C[:,1]]*t[:,None];center=p.mean(0);off=np.linalg.norm(center-(self.origin+lev*self.length*self.axis))
       valid=all(len(adj[e])==2 for e in comp) and len(comp)>=6
       rad=np.linalg.norm(p-(self.origin+lev*self.length*self.axis),axis=1)
       info.append({'count':len(comp),'closed':valid,'axis_mean_offset_m':float(off),'radial_max_m':float(rad.max())})
       if valid and off<.035 and rad.max()<.080:out.append((float(off),comp))
    if len(out)!=1:return [],{'components':info,'selected_count':len(out)}
    comp=out[0][1];start=min(comp);loop=[start];cur=start;pre=None
    while True:
       nxt=min(x for x in adj[cur]if x!=pre)
       if nxt==start:break
       assert nxt not in loop;loop.append(nxt);pre,cur=cur,nxt
    assert len(loop)==len(comp)
    ret=[(a,b,edges[a,b])for a,b in loop]
    return ret,{'components':info,'selected_count':1,'support_face_ids':[faces[frozenset((a,b))]for a,b in zip(loop,np.roll(np.array(loop),-1,axis=0))]if False else [faces[frozenset((loop[i],loop[(i+1)%len(loop)]))]for i in range(len(loop))]}
def metrics(P,L,axis):
    aa=np.array(L);a=aa[:,0].astype(int);b=aa[:,1].astype(int);z=aa[:,2,None];p=(1-z)*P[a]+z*P[b];c=p-p.mean(0)
    area=float(abs(np.einsum('ij,j->i',np.cross(c,np.roll(c,-1,axis=0)),axis).sum())*.5)
    return {'area_mm2':area*1e6,'perimeter_mm':float(np.linalg.norm(p-np.roll(p,-1,axis=0),axis=1).sum()*1e3),'axis_planarity_rms_mm':float(np.sqrt(np.mean((c@axis)**2))*1e3)}
def main():
    t=time.monotonic();s=Source();npz=np.load(NP);L={};rings={}
    for l in LEVELS:
       p,aux=s.loop(l);k=str(l);rings[k]=aux
       if p:
           L[k]=p;rings[k].update(metrics(s.P,p,s.axis))
           a=np.array(p);u=a[:,2];i=a[:,0].astype(int);j=a[:,1].astype(int);w=s.hw[s.ix];hw=(1-u)*w[i]+u*w[j]
           rings[k]['source_helper_support_mean']=float(hw.mean());rings[k]['source_helper_support_nonzero_count']=int((hw>0).sum())
    (D/'private-source-loops.json').write_text(json.dumps(L,indent=2)+'\n')
    raw_identity=np.max(np.abs(s.P[s.sid]-s.Praw))
    orig=PosedGLB(SRC);roww=s.W;Wphys=np.zeros((len(roww),len(s.joints)));np.add.at(Wphys,(np.arange(len(roww))[:,None],s.J),roww)
    Wdup=float(np.max(np.abs(Wphys-Wphys[s.ix][s.sid])))
    result={'source_sha256':SHA(SRC),'motion_sha256':SHA(MOT),'source_private_npz_sha256':SHA(NP),'motion_label':'actual prior mapped Pilot Guard rotation diagnostic; not original Siroino motion','actual_native_source':{'raw':len(s.Praw),'physical':len(s.P),'triangles':len(s.F),'source_face_id_order_exact':bool(np.array_equal(s.F,npz['F'])),'source_P_max_m':float(np.max(np.abs(s.P-npz['P']))),'raw_duplicate_P_max_m':float(raw_identity),'raw_duplicate_effective_W_max':Wdup},'source_native_axis':{'length_mm':s.length*1e3,'target_parent_axis':s.localaxis.tolist(),'donor_parent_axis':s.sourceaxis.tolist(),'axis_angle_deg':s.axis_diff,'max_common38_bind_local_angle_deg':max(s.bind_angular.values()),'helper_pivot_delta_mm':float(np.linalg.norm(s.world[s.h][:3,3]-s.origin)*1e3),'helper_is_leaf':True},'source_positive_helper_raw_rows':int((s.hw>0).sum()),'source_positive_helper_physical_rows':int((s.hw[s.ix]>0).sum()),'source_helper_weight_max':float(s.hw.max()),'duration':s.duration,'actual_key_count':len(s.keys),'rings':rings,'source_dev_phases':DEV,'held_phases_not_run':HELD,'development':[]}
    for ph in DEV:
       when=float(s.duration*ph);m=s.moves(when);angle,cond=s.twist(m);p,axis=s.posed(m);r={}
       for k,l in L.items():
         r[k]=metrics(p[s.ix],l,axis)
         r[k]['signed_area_loss_percent']=100*(1-r[k]['area_mm2']/rings[k]['area_mm2'])
       result['development'].append({'phase':ph,'time':when,'actual_axial_twist_deg':float(np.degrees(angle)),'swing_twist_norm':cond,'ring_metrics':r,'raw_duplicate_posed_P_max_m':float(np.max(np.abs(p-p[s.ix][s.sid])))})
    result['elapsed_s']=time.monotonic()-t
    (D/'source-qualification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
