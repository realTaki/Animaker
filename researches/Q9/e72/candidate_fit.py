"""Candidate-only physical azimuth choice within the actual rounded marker pixel. No held source target transforms, geometry or contact IDs."""
from qualify_interval import *
from native_moves import parts_from_moves
from source_frame_qualification import frame
from scipy.optimize import minimize_scalar
from fit_export import write,add
from copy import deepcopy
from physical import proper
NAME='e72_contact_6_states'
def feasible(center,M,pix,margin=1e-4):
 # Exact trigonometric closed pixel inequalities, small numeric inward margin.
 roots=[-np.pi,np.pi];limit=.5-margin
 for i in range(2):
    c=complex(M[i,0],M[i,1]);r=abs(c);angle=np.angle(c)
    if r<1e-12:continue
    for y in (pix[i]-limit,pix[i]+limit):
       z=(y-center[i])/r
       if abs(z)<=1+1e-12:
          a=np.arccos(np.clip(z,-1,1));roots.extend(((theta+np.pi)%(2*np.pi)-np.pi)for theta in (angle-a,angle+a))
 roots=np.unique(np.asarray(roots));out=[]
 for a,b in zip(roots,roots[1:]):
    t=(a+b)/2;point=center+M@np.array([np.cos(t),np.sin(t)])
    if (abs(point-pix)<=limit+1e-10).all():
       if out and abs(out[-1][1]-a)<1e-10:out[-1][1]=float(b)
       else:out.append([float(a),float(b)])
 if len(out)>1 and abs(out[0][0]+np.pi)<1e-9 and abs(out[-1][-1]-np.pi)<1e-9:out=[[out[-1][0],out[0][1]+2*np.pi]]+out[1:-1]
 return out
class Fit:
 def __init__(self,g):
    self.g=g;I={n.get('name'):i for i,n in enumerate(g.nodes)};self.arm=[I[x]for x in ('upperarm_l','lowerarm_l','hand_l')];self.bases=[frame(np.asarray(g.nodes[i]['translation']),np.array([1.,0.,0.]))for i in self.arm[1:]];self.lens=[np.linalg.norm(g.nodes[i]['translation'])for i in self.arm[1:]]
    i,k,name,p=next(x for x in g.surfaces()if x[2]=='Coat/0');skin=g.doc['skins'][g.nodes[i]['skin']];self.joints=skin['joints'];self.ib=g.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);at=p['attributes'];k=30244;self.P=g.array(at['POSITION'])[k];self.J=g.array(at['JOINTS_0'])[k].astype(int);ww=g.array(at['WEIGHTS_0'])[k].copy();self.W=ww/ww.sum();assert all(self.joints[j]in self.arm[:2]for j in self.J[self.W>0]);self.cam=Camera((.22,1.17,.09),.85,180,15,size=(640,640));self.p0=np.asarray(json.loads((E/'domain-qualification.json').read_text())['development_static_pole_clavicle_local'])
 def operator(self,z):
    a=np.asarray(z['oracle_shoulder_world']);h=np.asarray(z['oracle_wrist_world']);Rcl=np.asarray(z['oracle_clavicle_world_rotation']);Rh=np.asarray(z['oracle_wrist_world_rotation']);rolls=z['oracle_segment_roll_rad'];ax=unit(h-a);d=np.linalg.norm(h-a);rr=(self.lens[0]**2+d*d-self.lens[1]**2)/(2*d);rad2=self.lens[0]**2-rr*rr;assert rad2>1e-8
    v=Rcl@self.p0;v=unit(v-ax*(v@ax));u=np.cross(ax,v)
    def state(theta):
       pole=v*np.cos(theta)+u*np.sin(theta);e=a+rr*ax+np.sqrt(rad2)*pole;nrm=unit(np.cross(pole,ax));RU=frame(e-a,nrm)@Rotation.from_rotvec([0,rolls[0],0]).as_matrix()@self.bases[0].T;RL=frame(h-e,nrm)@Rotation.from_rotvec([0,rolls[1],0]).as_matrix()@self.bases[1].T
       q=np.stack([Rotation.from_matrix(Rcl.T@RU).as_quat(),Rotation.from_matrix(RU.T@RL).as_quat(),Rotation.from_matrix(RL.T@Rh).as_quat()]);point=np.zeros(3)
       for jj,w in zip(self.J,self.W):
          if not w:continue
          bone=self.joints[jj];R,O=(RU,a)if bone==self.arm[0]else(RL,e);x=self.ib[jj]@np.r_[self.P,1.];point+=w*(R@x[:3]+O)
       return q,self.cam(point[None])[0,:2]
    return state
 def moves(self,z,q):
    common={(int(r['node']),r['path']):np.asarray(r['v'],float)for r in z['actual_common_nonarm_channel_values']};assert len(common)==50 and all(k[0]not in self.arm for k in common)
    common.update({(k,'rotation'):np.asarray(q[j],'<f4').astype(float)for j,k in enumerate(self.arm)});return common
 def counts(self,z,q):
    p={x.name:x for x in parts_from_moves(self.g,self.moves(z,q))};x,_=proper(p);count={k:len(v)for k,v in x.items()};xy=self.cam(p['Coat/0'].points[30244][None])[0,:2]
    obs=np.asarray(z['observed_rounded_pixel_center_xy']);return count,xy,float(np.sum((xy-obs)**2))
def main():
 t0=time.monotonic();g=PosedGLB(SRC);assert SHA(SRC)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede';fit=Fit(g);z=json.loads((D/'private-held-controls.json').read_text())['rows'];plan=[]
 # Precompute candidate-independent pixel support from sanitized controls only, before any scoring.
 for r in z:
    state=fit.operator(r);obs=r['observed_rounded_pixel_center_xy'];qual=r['qualified_marker'];iv=[];ellipse=None
    if qual:
       p0=state(0)[1];p1=state(np.pi/2)[1];p2=state(np.pi)[1];center=(p0+p2)/2;M=np.column_stack((p0-center,p1-center));sv=np.linalg.svd(M,compute_uv=False);ellipse=float(sv[-1]/sv[0]);iv=feasible(center,M,np.asarray(obs));qual=len(iv)==1 and ellipse>=.20-1e-8 and iv[0][1]-iv[0][0]>=1e-5
    plan.append({'phase':r['phase'],'time':r['time'],'visible_marker_qualified':r['qualified_marker'],'feasible':bool(qual),'interval_rad':iv,'predicted_ellipse_minor_major':ellipse})
 (D/'candidate-independent-support.json').write_text(json.dumps(plan,indent=2)+'\n')
 if sum(x['feasible']for x in plan)<5:raise RuntimeError('STOP insufficient source qualified exact-pixel intervals')
 out=[]
 for r,p in zip(z,plan):
    if not p['feasible']:
       q,_=fit.operator(r)(0);out.append({'phase':r['phase'],'time':r['time'],'qualified':False,'A_quats':q.tolist(),'B_quats':q.tolist(),'A_angle_rad':0.,'B_angle_rad':0.,'options':[]});continue
    state=fit.operator(r);obs=np.asarray(r['observed_rounded_pixel_center_xy']);lo,hi=p['interval_rad'][0];error=lambda t:float(np.sum((state(t)[1]-obs)**2))
    sol=minimize_scalar(error,bounds=(lo,hi),method='bounded',options={'xatol':1e-12});theta=float(min([lo,hi,float(sol.x)],key=lambda x:(error(x),x)))
    angles=[theta]+[lo+(hi-lo)*k for k in [.02,.25,.50,.75,.98]];angles=list(dict.fromkeys(angles));options=[];poses=[]
    for a in angles:
      q,_=state(a);counts,xy,e=fit.counts(r,q);assert (abs(xy-obs)<=.5+1e-8).all()
      options.append({'angle_rad':a,'actual_candidate_only_proper_by_owner':counts,'actual_candidate_only_total_proper':sum(counts.values()),'actual_pixel_xy':xy.tolist(),'actual_squared_pixel_center_residual':e});poses.append(q)
      if time.monotonic()-t0>150:raise RuntimeError('candidate-only optimization exceeded 150s cap')
    select=min(range(len(options)),key=lambda k:(options[k]['actual_candidate_only_total_proper'],options[k]['actual_squared_pixel_center_residual'],abs(angles[k]-theta),angles[k]))
    out.append({'phase':r['phase'],'time':r['time'],'qualified':True,'A_quats':poses[0].tolist(),'B_quats':poses[select].tolist(),'A_angle_rad':theta,'B_angle_rad':angles[select],'A_option_index':0,'B_option_index':int(select),'options':options})
    print(r['phase'],len(options),'candidate-only count',options[0]['actual_candidate_only_total_proper'],options[select]['actual_candidate_only_total_proper'],'elapsed',time.monotonic()-t0,flush=True)
    (D/'partial-candidate-search.json').write_text(json.dumps(out,indent=2)+'\n')
 # Standard original native document, appended partial six-state diagnostic; exact actual source 50 nonarm references.
 for a in 'AB':
    d=deepcopy(g.doc);b=bytearray(g.file.bin);cl=deepcopy(g.clip(CLIP));cl['name']=NAME;ti=add(d,b,np.asarray([r['time']for r in out]),'SCALAR');rot=np.asarray([r[a+'_quats']for r in out])
    for j,node in enumerate(fit.arm):
      vals=rot[:,j].copy()
      for k in range(1,len(vals)):
         if vals[k]@vals[k-1]<0:vals[k]*=-1
      sm=len(cl['samplers']);vi=add(d,b,vals,'VEC4');cl['samplers'].append({'input':ti,'output':vi,'interpolation':'LINEAR'});next(x for x in cl['channels']if x['target']=={'node':node,'path':'rotation'})['sampler']=sm
    d['animations'].append(cl);write(D/f'private-{a}.glb',d,bytes(b))
 (D/'candidate-search.json').write_text(json.dumps({'rows':out,'elapsed_s':time.monotonic()-t0,'scope':'actual candidate-only counts all selected source faces with full opaque source context; no true held target coordinates or pair IDs read during search; candidate choices only within the exact observed pixel cell'},indent=2)+'\n')
 (D/'export-receipt.json').write_text(json.dumps({'candidate_sha256':{a:SHA(D/f'private-{a}.glb')for a in 'AB'},'source_29_clips_preserved':True,'total_candidate_only_options':sum(len(r['options'])for r in out),'qualified':sum(r['qualified']for r in out),'candidate_only_search_time_s':time.monotonic()-t0},indent=2)+'\n')
if __name__=='__main__':main()
