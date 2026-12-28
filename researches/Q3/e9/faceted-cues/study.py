"""Actual e9 native geometry -> matched RGB -> RGB-only edge detection -> held truth score."""
import argparse,ctypes as C,hashlib,json,math,subprocess,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt,binary_dilation
R=Path(__file__).resolve().parent
cfg=json.loads((R/'config.json').read_text())
S=cfg['camera']['S'];q=cfg['detect'];classes=['rail','circumference','longitudinal_other','diagonal','pole']
roles=['Willow','Manju'];modes=['smooth','flat','wire']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def outjson(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def verify_source(src):
 for f,v in cfg['source_fields'].items():assert sha(src/f)==v,f
 assert sha(src.parent/'config.json')==cfg['previous_e9_source_config_sha256']
 assert sha(src/'evaluation/result.json')==cfg['previous_e9_result_sha256']
def ptr(x):return C.c_void_p(x.ctypes.data)
def unit(x):
 return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
def basis(yaw,pitch):
 y,p=np.deg2rad([yaw,pitch]);z=np.array([np.sin(y)*np.cos(p),np.sin(p),np.cos(y)*np.cos(p)]);x=np.array([np.cos(y),0,-np.sin(y)]);u=np.cross(z,x);return np.stack([x,u,z],axis=1)
def get_truth(src,role):
 f=src/'eval-only'
 rec=json.loads((f/f'{role}-receipt.json').read_text());g=np.load(f/f'{role}-context.npz')
 ps=[];fs=[];owners=[];offsets={};n=0;H=rec['H']
 for i,m in enumerate(rec['context']):
  P=np.ascontiguousarray(g[m['key']+'_P'],dtype='f8');F=np.ascontiguousarray(g[m['key']+'_F'],dtype='i4')
  assert P.shape==(m['V'],3) and F.shape==(m['T'],3)
  offsets[m['name']]=(i,n,P,F);ps.append(P);fs.append(F+n);owners.append(np.full(len(F),i,'i4'));n+=len(P)
 P=np.concatenate(ps);F=np.concatenate(fs);O=np.concatenate(owners)
 # Area-weighted geometric normals per native primitive index; no stored normals, no source UV seam merge.
 cross=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
 for j in range(3):np.add.at(N,F[:,j],cross)
 N=unit(N);FN=unit(cross)
 center=(P.min(0)+P.max(0))/2;span=2*np.linalg.norm(P-center,axis=1).max()*cfg['camera']['padding'];locks=[]
 for m in rec['locks']:
  z=np.load(f/f"{m['id']}-native.npz");oid,offset,p0,f0=offsets[m['name']]
  assert np.array_equal(p0,z['P']) and np.array_equal(f0,z['F'])
  a=np.asarray(z['R'],int);rt=int(z['root']);tp=int(z['tip']);rows=np.full(len(p0),-1);cols=rows.copy()
  rows[a.ravel()]=np.repeat(np.arange(len(a)),12);cols[a.ravel()]=np.tile(np.arange(12),len(a))
  edges=np.unique(np.sort(np.concatenate([f0[:,[0,1]],f0[:,[1,2]],f0[:,[2,0]]]),axis=1),axis=0)
  cdict={k:[] for k in classes};circ={i:[] for i in range(len(a))}
  for i,j in edges:
   if i in [rt,tp] or j in [rt,tp]:kind='pole'
   elif rows[i]==rows[j]:
    assert (cols[i]-cols[j])%12 in [1,11];kind='circumference';circ[rows[i]].append([i,j])
   elif cols[i]==cols[j]:
    assert abs(rows[i]-rows[j])==1;kind='rail' if cols[i] in (0,6) else 'longitudinal_other'
   else:
    assert abs(rows[i]-rows[j])==1;kind='diagonal'
   cdict[kind].append([i,j])
  stations=np.rint(np.linspace(0,len(a)-1,q['station_count'])).astype(int);assert len(set(stations))==q['station_count']
  locks.append({'id':m['id'],'oid':oid,'offset':offset,'n':len(p0),'classes':cdict,'circ':circ,'R':a,'stations':stations})
 return P,F,O,N,FN,center,span,H,locks
def initlib():
 lib=R/'raster.so'
 if not lib.exists():subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(R/'raster.cpp'),'-o',str(lib)],check=True)
 x=C.CDLL(str(lib));x.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)];x.visibility.argtypes=[C.c_int,C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_double,C.c_void_p];return x
def project(P,center,B,span):
 Q=(P-center)@B;Q[:,:2]*=S/span;Q[:,1]*=-1;Q[:,:2]+=S/2;return np.ascontiguousarray(Q)
def vis(lib,X,F,Y,H):
 Y=np.ascontiguousarray(Y,dtype='f8').reshape(-1,3);v=np.zeros(len(Y),'u1');lib.visibility(S,ptr(X),ptr(F),len(F),ptr(Y),len(Y),q['visibility_rel_H']*H,ptr(v));return v.astype(bool)
def sample_edges(X,edges):
 if not len(edges):return np.empty((0,3))
 ps=[]
 for i,j in edges:
  a,b=X[i],X[j];n=max(1,int(np.ceil(np.linalg.norm((a-b)[:2])/q['edge_step_px'])))
  # Sample interior of each edge segment to avoid double-weight vertices.
  t=(np.arange(n)+.5)/n;ps.append(a+(b-a)*t[:,None])
 return np.concatenate(ps)
def pixels(Y,M):
 p=np.floor(Y[M,:2]).astype('i4');assert ((p>=0)&(p<S)).all()
 return np.unique(p[:,1]*S+p[:,0]).astype('i4')
def make_capture(src,stage):
 verify_source(src);lib=initlib();root=R/stage
 assert not root.exists();(root/'rgb').mkdir(parents=True);(root/'truth').mkdir()
 receipts={};L=unit(np.asarray(cfg['render']['light_camera_xyz'],'f8'));rc=cfg['render']
 for role in roles:
  P,F,O,N,FN,center,span,H,locks=get_truth(src,role)
  for k,(yaw,pitch) in enumerate(cfg['camera'][stage]):
   id=f'{role}-{k:02d}';B=basis(yaw,pitch);X=project(P,center,B,span);n=np.ascontiguousarray(N@B);fn=np.ascontiguousarray(FN@B)
   depth=np.full((S,S),-np.inf,'f8');ids=np.full((S,S),-1,'i4');face=ids.copy();imgs=[np.full((S,S),rc['background_srgb'],'u1') for _ in modes]
   lib.raster(S,ptr(X),ptr(n),ptr(fn),ptr(F),len(F),ptr(O),ptr(L),rc['ambient'],rc['direct'],rc['hair_and_head_same_linear_albedo'],rc['wire_halfwidth_px'],ptr(depth),ptr(ids),ptr(face),*[ptr(a) for a in imgs])
   assert np.any(ids>=0) and np.all(ids[[0,-1],:]<0) and np.all(ids[:,[0,-1]]<0)
   for md,a in zip(modes,imgs):Image.fromarray(a).convert('RGB').save(root/'rgb'/f'{id}-{md}.png')
   arrays={'ids':ids,'face':face,'depth':depth};mrs=[]
   for lk in locks:
    name=lk['id'];o=lk['offset'];local=X[o:o+lk['n']]
    m={'id':name,'oid':lk['oid'],'classes':{},'stations':[]}
    for cl,ed in lk['classes'].items():
     z=sample_edges(local,ed);v=vis(lib,X,F,z,H);px=pixels(z,v);arrays[name+'_'+cl]=px
     m['classes'][cl]={'total_projected_samples':len(z),'visible_projected_samples':int(v.sum()),'distinct_visible_pixels':len(px),'native_edge_count':len(ed)}
    for st in lk['stations']:
     a=local[lk['R'][st,[0,6]]];v=vis(lib,X,F,a,H);width=float(np.linalg.norm(a[1,:2]-a[0,:2]))
     ring=sample_edges(local,lk['circ'][st]);rv=vis(lib,X,F,ring,H);rpx=pixels(ring,rv);arrays[f'{name}_row{st}']=rpx
     m['stations'].append({'native_row':int(st),'endpoints_xy':a[:,:2].tolist(),'visible':v.tolist(),'width_px':width,'eligible_width':bool(v.all() and width>=q['min_width_px']),'ring_visible_samples':int(rv.sum()),'ring_total_samples':len(rv),'ring_visible_pixels':len(rpx)})
    mrs.append(m)
   np.savez_compressed(root/'truth'/f'{id}.npz',**arrays)
   rec={'role':role,'yaw':yaw,'pitch':pitch,'center':center.tolist(),'span':span,'H':H,'source_parts':int(O.max()+1),'source_triangles':len(F),'locks':mrs}
   outjson(root/'truth'/f'{id}.json',rec)
   receipts[id]={'truth_npz_sha256':sha(root/'truth'/f'{id}.npz'),'truth_json_sha256':sha(root/'truth'/f'{id}.json'),'RGB_sha256':{md:sha(root/'rgb'/f'{id}-{md}.png')for md in modes}}
   print(stage,id,[(m['id'],m['classes']['rail']['distinct_visible_pixels'],sum(s['eligible_width']for s in m['stations']))for m in mrs],flush=True)
 outjson(root/'capture-receipt.json',receipts)
def detect(image,threshold):
 # This function never accepts geometry, owner IDs, station or annotation data.
 p=cv2.imread(str(image),cv2.IMREAD_GRAYSCALE);assert p.shape==(S,S)
 p=cv2.GaussianBlur(p,(3,3),q['gaussian_sigma'],borderType=cv2.BORDER_REPLICATE)
 return cv2.Canny(p,int(threshold[0]),int(threshold[1]),L2gradient=True)>0
def detector_stage(stage,threshold):
 root=R/stage; tag='-'.join(map(str,threshold));d=root/'edges'/tag;d.mkdir(parents=True,exist_ok=False)
 receipt={}
 for image in sorted((root/'rgb').glob('*.png')):
  x=detect(image,threshold);p=d/image.name;Image.fromarray(x.astype('u1')*255).save(p)
  receipt[image.name]={'input_sha256':sha(image),'edge_sha256':sha(p),'edge_pixels':int(x.sum())}
 outjson(d/'receipt.json',receipt)
def rate(n,d):return float(n/d) if d else None
def widths(E,v):
 # Explicit oracle conditional: two endpoint neighborhoods supplied only in evaluator.
 # Use centers of detected RGB pixels, never move a point to fit shape.
 if not v['eligible_width']:return None
 a=np.asarray(v['endpoints_xy'],'f8');a0=[];a1=[]
 for pt,store in zip(a,[a0,a1]):
  x0=max(0,int(np.floor(pt[0]-q['match_px'])));x1=min(S-1,int(np.floor(pt[0]+q['match_px'])))
  y0=max(0,int(np.floor(pt[1]-q['match_px'])));y1=min(S-1,int(np.floor(pt[1]+q['match_px'])))
  p=np.argwhere(E[y0:y1+1,x0:x1+1]);p=p[:,::-1]+[x0+.5,y0+.5];d=np.linalg.norm(p-pt,axis=1)
  store.extend([(float(g),t)for g,t in zip(d,p)if g<=q['match_px']])
 candidates=[(x[0]+y[0],x[1],y[1])for x in a0 for y in a1 if not np.array_equal(x[1],y[1])]
 if not candidates:return {'supported':False}
 _,b,c=min(candidates,key=lambda z:z[0]);return {'supported':True,'center_error_px':float(np.linalg.norm((b+c-a[0]-a[1])/2)),'width_error_px':float(abs(np.linalg.norm(c-b)-v['width_px']))}
def score_stage(stage,threshold):
 root=R/stage;tag='-'.join(map(str,threshold));d=root/'edges'/tag;rows=[]
 for file in sorted((root/'truth').glob('*.json')):
  id=file.stem;rec=json.loads(file.read_text());t=np.load(root/'truth'/f'{id}.npz');ids=t['ids']
  for mode in modes:
   E=np.asarray(Image.open(d/f'{id}-{mode}.png'))>0;dist=distance_transform_edt(~E) if E.any() else np.full(E.shape,np.inf);flatdist=dist.ravel()
   for lk in rec['locks']:
    l=lk['id'];roi=binary_dilation(ids==lk['oid'],iterations=2);rp=t[l+'_rail'];tm=np.zeros((S,S),bool);tm.ravel()[rp]=True
    # Near-rail precision for all detected pixels in oracle visible-lock neighborhood.
    D=distance_transform_edt(~tm) if rp.size else np.full(tm.shape,np.inf)
    e=E&roi;prec_num=int((e&(D<=q['match_px'])).sum());prec_den=int(e.sum())
    c={}
    for cl in classes:
     px=t[l+'_'+cl];c[cl]={**lk['classes'][cl],'matched_pixels':int((flatdist[px]<=q['match_px']).sum())}
    rows0=[]
    for v in lk['stations']:
     w=widths(E,v);rp=t[f"{l}_row{v['native_row']}"];rr=int((flatdist[rp]<=q['match_px']).sum())
     row={'native_row':v['native_row'],'eligible_width':v['eligible_width'],'endpoint_visible':v['visible'],'width_px':v['width_px'],'width':w,'row_visible_pixels':len(rp),'row_detected_pixels':rr,'row_eligible':len(rp)>=2,'row_supported':bool(len(rp)>=2 and rr/len(rp)>=q['station_ring_recall'])}
     rows0.append(row)
    rows.append({'role':rec['role'],'view':id,'yaw':rec['yaw'],'pitch':rec['pitch'],'lock':l,'mode':mode,'ROI_pixels':int(roi.sum()),'rail_predicted_pixels':prec_den,'rail_matched_predicted_pixels':prec_num,'classes':c,'stations':rows0})
 return rows
def aggregate(rows):
 out={}
 for role in roles:
  out[role]={}
  for mode in modes:
   v=[r for r in rows if r['role']==role and r['mode']==mode];rr=sum(r['classes']['rail']['distinct_visible_pixels']for r in v);mm=sum(r['classes']['rail']['matched_pixels']for r in v);pn=sum(r['rail_matched_predicted_pixels']for r in v);pd=sum(r['rail_predicted_pixels']for r in v)
   sta=[s for r in v for s in r['stations']];eligible=[s for s in sta if s['eligible_width']];good=[s['width']for s in eligible if s['width']['supported']]
   cs={}
   for cl in classes:
    den=sum(r['classes'][cl]['distinct_visible_pixels']for r in v);num=sum(r['classes'][cl]['matched_pixels']for r in v);total=sum(r['classes'][cl]['total_projected_samples']for r in v);visn=sum(r['classes'][cl]['visible_projected_samples']for r in v)
    cs[cl]={'visible_pixels':den,'matched_pixels':num,'recall':rate(num,den),'total_samples':total,'visible_samples':visn,'visible_fraction':rate(visn,total)}
   out[role][mode]={'rail_recall':rate(mm,rr),'rail_precision':rate(pn,pd),'visible_rail_pixels':rr,'detected_roi_pixels':pd,'width_total_stations':len(sta),'width_both_visible_eligible':len(eligible),'width_supported':len(good),'width_support_rate':rate(len(good),len(eligible)),'width_MAE_px_supported':float(np.mean([s['width_error_px']for s in good]))if good else None,'center_MAE_px_supported':float(np.mean([s['center_error_px']for s in good]))if good else None,'ring_stations_visible':sum(s['row_eligible']for s in sta),'ring_stations_supported':sum(s['row_supported']for s in sta),'classes':cs}
 return out
def choose():
 assert not (R/'held').exists() and not (R/'threshold-freeze.json').exists()
 train=R/'training';records=[]
 for th in q['low_high']:
  detector_stage('training',th);rows=score_stage('training',th);agg=aggregate(rows);f=[]
  for role in roles:
   for md in ['smooth','flat']:
    a=agg[role][md];r,p=a['rail_recall']or 0,a['rail_precision']or 0;f.append(2*r*p/(r+p) if r+p else 0)
  records.append({'threshold':th,'macro_F1':float(np.mean(f)),'aggregate':agg})
  print('train',th,records[-1]['macro_F1'],flush=True)
 chosen=max(records,key=lambda y:(y['macro_F1'],-y['threshold'][0]))
 outjson(R/'threshold-freeze.json',{'training_capture_sha256':sha(train/'capture-receipt.json'),'config_sha256':sha(R/'config.json'),'source_prereg_sha256':sha(R/'prereg.sha256'),'records':records,'selected':chosen['threshold'],'selection':'macro F1 smooth+flat per role only; lower on exact tie'})
def held_score():
 t=json.loads((R/'threshold-freeze.json').read_text());th=t['selected'];assert t['training_capture_sha256']==sha(R/'training/capture-receipt.json') and t['source_prereg_sha256']==sha(R/'prereg.sha256')
 detector_stage('held',th);rows=score_stage('held',th);agg=aggregate(rows);gates={};lim=cfg['gates']
 for role in roles:
  a,b=map(agg[role].get,['smooth','flat']);common={}
  for r in rows:
   if r['role']!=role or r['mode']=='wire':continue
   for s in r['stations']:
    if s['width'] and s['width']['supported']:common.setdefault((r['view'],r['lock'],s['native_row']),{})[r['mode']]=s['width']
  pair=[x for x in common.values()if len(x)==2];delta={}
  for k in ['center_error_px','width_error_px']:
   delta[k]={md:float(np.mean([x[md][k]for x in pair])) if pair else None for md in ['smooth','flat']}
  support=a['visible_rail_pixels']>=q['min_support_rail_pixels'] and a['width_both_visible_eligible']>=q['min_support_width_pairs']
  gates[role]={'support':support,'rail_recall_gain':bool(support and a['rail_recall'] is not None and b['rail_recall'] is not None and b['rail_recall']-a['rail_recall']>=lim['flat_rail_recall_gain_min']),'rail_precision_noninferiority':bool(support and a['rail_precision']is not None and b['rail_precision']is not None and b['rail_precision']>=a['rail_precision']-lim['flat_rail_precision_loss_max']),'width_coverage_gain':bool(support and b['width_support_rate']-a['width_support_rate']>=lim['flat_paired_width_support_gain_min']),'common_supported_error_noninferiority':bool(support and pair and all(v['flat']<=v['smooth']+lim['flat_width_and_center_MAE_worsening_max_px']for v in delta.values())),'common_matched_stations':len(pair),'common_error':delta}
 passed=all(all(x[k]for k in ['support','rail_recall_gain','rail_precision_noninferiority','width_coverage_gain','common_supported_error_noninferiority'])for x in gates.values())
 result={'threshold_freeze_sha256':sha(R/'threshold-freeze.json'),'held_capture_sha256':sha(R/'held/capture-receipt.json'),'detector_receipt_sha256':sha(R/'held/edges'/'-'.join(map(str,th))/'receipt.json'),'selected_threshold':th,'aggregate':agg,'gates':gates,'narrow_pass':passed,'rows':rows,'scope':'RGB-only generic edge detection; native camera framing, source-selected lock identity and evaluation transects are oracle assistance. Width/center/ring support conditional on true projected locations; no inferred correspondence/depth/mesh.'}
 outjson(R/'result.json',result);print(json.dumps({'aggregate':agg,'gates':gates,'narrow_pass':passed},indent=2),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['training','choose','held','score']);p.add_argument('--source',type=Path,required=True);a=p.parse_args()
 verify_source(a.source)
 if a.action=='training':make_capture(a.source,'training')
 elif a.action=='choose':choose()
 elif a.action=='held':
  t=json.loads((R/'threshold-freeze.json').read_text());assert t['source_prereg_sha256']==sha(R/'prereg.sha256')
  make_capture(a.source,'held')
 else:held_score()
if __name__=='__main__':main()
