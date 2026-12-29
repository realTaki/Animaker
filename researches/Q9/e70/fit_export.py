"""Isolated estimator receives source neutral bind mesh/weights and sanitized controls ONLY. No source held pose target reads."""
from scout import *
from source_frame_qualification import frame
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize_scalar
from copy import deepcopy
import struct
NAME='e70_elbow_6_states'
def write(path,doc,data):
 doc['buffers'][0]['byteLength']=len(data);js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*((-len(js))%4);data+=b'\0'*((-len(data))%4)
 path.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(data))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(data),b'BIN\0')+data)
def add(d,b,arr,ty):
 a=np.ascontiguousarray(arr,'<f4');b+=b'\0'*((-len(b))%4);i=len(d['bufferViews']);d['bufferViews'].append({'buffer':0,'byteOffset':len(b),'byteLength':a.nbytes});b+=a.tobytes();rr={'bufferView':i,'componentType':5126,'count':len(a),'type':ty};k=len(d['accessors'])
 if ty=='SCALAR':rr.update(min=[float(a.min())],max=[float(a.max())])
 d['accessors'].append(rr);return k
def solve(g,rows):
 ids={n.get('name'):i for i,n in enumerate(g.nodes)};arm=[ids[x]for x in ('upperarm_l','lowerarm_l','hand_l')];L=[frame(np.array(g.nodes[i]['translation']),np.array([1.,0.,0.]))for i in arm[1:]];length=[np.linalg.norm(g.nodes[i]['translation'])for i in arm[1:]]
 _,_,n,p=next(x for x in g.surfaces()if x[2]=='Coat/0');i=next(x[0]for x in g.surfaces()if x[2]=='Coat/0');skin=g.doc['skins'][g.nodes[i]['skin']];ib=g.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);at=p['attributes'];k=30244;P=g.array(at['POSITION'])[k];J=g.array(at['JOINTS_0'])[k].astype(int);w=g.array(at['WEIGHTS_0'])[k];w/=w.sum();assert all(skin['joints'][j]in arm[:2]for j in J[w>1e-8]);cam=Camera((.22,1.17,.09),.85,180,15,size=(640,640));p0=np.asarray(json.loads((D/'domain-qualification.json').read_text())['development_static_pole_clavicle_local']);out=[]
 for z in rows:
    a=np.asarray(z['oracle_shoulder_world']);h=np.asarray(z['oracle_wrist_world']);Rcl=np.asarray(z['oracle_clavicle_world_rotation']);Rh=np.asarray(z['oracle_wrist_world_rotation']);rolls=z['oracle_segment_roll_rad'];ax=unit(h-a);d=np.linalg.norm(h-a);r0=(length[0]**2+d*d-length[1]**2)/(2*d);rad2=length[0]**2-r0*r0;assert rad2>1e-8
    v=Rcl@p0;v=unit(v-ax*(v@ax));u=np.cross(ax,v)
    def state(theta):
       pole=v*np.cos(theta)+u*np.sin(theta);e=a+r0*ax+np.sqrt(rad2)*pole;nrm=unit(np.cross(pole,ax));ru=frame(e-a,nrm)@Rotation.from_rotvec([0,rolls[0],0]).as_matrix()@L[0].T;rl=frame(h-e,nrm)@Rotation.from_rotvec([0,rolls[1],0]).as_matrix()@L[1].T
       vals=np.stack([Rotation.from_matrix(Rcl.T@ru).as_quat(),Rotation.from_matrix(ru.T@rl).as_quat(),Rotation.from_matrix(rl.T@Rh).as_quat()]);point=np.zeros(3)
       for jj,ww in zip(J,w):
          if not ww:continue
          bone=skin['joints'][jj];R,origin=(ru,a)if bone==arm[0]else (rl,e)
          q=ib[jj]@np.r_[P,1.];point+=ww*(R@q[:3]+origin)
       return vals,cam(point[None])[0,:2]
    qa,xy0=state(0.);theta=0.;qualified=z['qualified_marker'];res=None;ellipse=None
    if qualified:
       xy90=state(np.pi/2)[1];xy180=state(np.pi)[1];center=(xy0+xy180)/2;M=np.column_stack((xy0-center,xy90-center));sv=np.linalg.svd(M,compute_uv=False);ellipse=float(sv[-1]/sv[0]);obs=np.asarray(z['observed_rounded_pixel_center_xy']);assert ellipse>=.20-1e-8
       init=np.linalg.solve(M,obs-center);guess=float(np.arctan2(init[1],init[0]));f=lambda t:float(np.sum((state(t)[1]-obs)**2));opt=minimize_scalar(f,bounds=(guess-.15,guess+.15),method='bounded',options={'xatol':1e-11});theta=float(opt.x);res=float(np.sqrt(opt.fun));assert np.isfinite(theta)
    qb,xyb=state(theta);out.append({'phase':z['phase'],'time':z['time'],'qualified_marker':qualified,'A_quats':qa.tolist(),'B_quats':qb.tolist(),'B_azimuth_delta_deg':float(np.degrees(theta)),'B_marker_residual_px':res,'predicted_projection_ellipse_minor_major':ellipse})
 return arm,out
def main():
 g=PosedGLB(SRC);assert SHA(SRC)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede';rows=json.loads((D/'private-held-controls.json').read_text())['rows'];arm,out=solve(g,rows)
 # Source document preserved; original nonarm native channel references reused in the appended diagnostic clip, original clip untouched. Only three new quaternion samplers at six states.
 for a in 'AB':
   d=deepcopy(g.doc);b=bytearray(g.file.bin);cl=deepcopy(g.clip(CLIP));cl['name']=NAME;times=np.array([r['time']for r in out]);ti=add(d,b,times,'SCALAR');rot=np.array([r[a+'_quats']for r in out])
   for j,node in enumerate(arm):
      vals=rot[:,j].copy()
      for k in range(1,len(vals)):
         if vals[k]@vals[k-1]<0:vals[k]*=-1
      sm=len(cl['samplers']);vi=add(d,b,vals,'VEC4');cl['samplers'].append({'input':ti,'output':vi,'interpolation':'LINEAR'})
      target=next(x for x in cl['channels']if x['target']=={'node':node,'path':'rotation'});target['sampler']=sm
   d['animations'].append(cl);write(D/f'private-{a}.glb',d,bytes(b))
 (D/'private-fit-output.json').write_text(json.dumps(out,indent=2)+'\n');(D/'export-receipt.json').write_text(json.dumps({'candidate_sha256':{a:SHA(D/f'private-{a}.glb')for a in 'AB'},'candidate_arm_channels':[g.nodes[i]['name']for i in arm],'source_original_animations':len(g.doc['animations']),'actual_held_state_count':len(rows),'qualified_B_state_count':sum(x['qualified_marker']for x in out),'marker_residual_px':[x['B_marker_residual_px']for x in out]},indent=2)+'\n')
if __name__=='__main__':main()
