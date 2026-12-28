"""Frozen actual binary physical, visibility, and fixed-view source silhouette evaluation."""
from pathlib import Path
import json,sys
import numpy as np
from scipy import ndimage
from PIL import Image
import cv2
from build import D,read_glb,accessor,closest,winding,sha
sys.path.insert(0,'/home/ubuntu/animaker-migration62/consolidated-role-worktree/base/qa')
import strict_crossing_gate as g
O=D.parent/'observations';B='G42';C='G43';target='U3 right underlayer';host='R1 right outer wave'
def load(path):
 j,b=read_glb(path);out={}
 for n in j['nodes']:
  if 'mesh' not in n:continue
  assert not any(k in n for k in ('matrix','translation','rotation','scale'))
  m=j['meshes'][n['mesh']];assert len(m['primitives'])==1
  q=m['primitives'][0];out[n.get('extras',{}).get('originalName',n['name'])]=(accessor(j,b,q['attributes']['POSITION']).astype(float),accessor(j,b,q['indices']).astype(int).reshape(-1,3))
 return out
def cross(a,b):
 p,f=a;q,h=b;t=p[f];v=q[h];lo=np.maximum(t.min((0,1)),v.min((0,1)));hi=np.minimum(t.max((0,1)),v.max((0,1)))
 if (lo>hi).any():return np.empty((0,2),int)
 i=np.flatnonzero(((t.max(1)>=lo)&(t.min(1)<=hi)).all(1));k=np.flatnonzero(((v.max(1)>=lo)&(v.min(1)<=hi)).all(1))
 if not len(i) or not len(k):return np.empty((0,2),int)
 r=g.cross_exact(p,f[i],q,h[k]);return np.c_[i[r[:,0]],k[r[:,1]]]
def topology(a):
 p,f=a;t=p[f];raw=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);area=np.linalg.norm(raw,axis=1);N=raw/area[:,None]
 e=np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]));i=np.tile(np.arange(len(f)),3);edges={}
 for ix,(x,y) in zip(i,e):edges.setdefault(tuple(sorted((x,y))),[]).append((int(ix),x<y))
 turns={e:float(np.degrees(np.arccos(np.clip(N[v[0][0]]@N[v[1][0]],-1,1)))) for e,v in edges.items() if len(v)==2}
 r={'V':len(p),'T':len(f),'open':sum(len(v)==1 for v in edges.values()),'nonmanifold':sum(len(v)>2 for v in edges.values()),'wrong_winding':sum(len(v)==2 and v[0][1]==v[1][1] for v in edges.values()),'degenerate':int((area<1e-12).sum()),'volume':float(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6)}
 return r,area,N,turns,edges
def physical(m,head):
 names=list(m);selfs=set();pairs=set();heads=set();tops={}
 for i,n in enumerate(names):
  p,f=m[n];tops[n]=topology(m[n])[0]
  selfs.update((n,int(a),int(b)) for a,b in g.exact(p,f,np.ones(len(f),bool)))
  for o in names[:i]:pairs.update((n,o,int(a),int(b)) for a,b in cross(m[n],m[o]))
  for o in head:heads.update((n,o,int(a),int(b)) for a,b in cross(m[n],head[o]))
 return selfs,pairs,heads,tops
def stats(a):
 a=np.asarray(a,float);return {'mean':float(a.mean()),'p95':float(np.percentile(a,95)),'max':float(a.max())}
W,H=560,700;YAW=[0,45,90,135,180,-135,-90,-45]
def project(p,yaw):
 a=np.deg2rad(yaw);right=np.array([np.cos(a),0,-np.sin(a)]);near=np.array([np.sin(a),0,np.cos(a)]);q=p-np.array([0,1.475,0]);sc=H/.92
 return np.c_[q@right*sc+W/2,H/2-q[:,1]*sc,q@near]
def depth(m,yaw,z=None):
 if z is None:z=np.full((H,W),-np.inf)
 for p,f in m.values():
  tr=project(p,yaw)[f];mins=np.floor(tr[:,:,:2].min(1)).astype(int);maxs=np.ceil(tr[:,:,:2].max(1)).astype(int)
  ids=np.where((maxs[:,0]>=0)&(maxs[:,1]>=0)&(mins[:,0]<W)&(mins[:,1]<H))[0]
  for k in ids:
   a,b,c=tr[k];x0=max(0,mins[k,0]);x1=min(W-1,maxs[k,0]);y0=max(0,mins[k,1]);y1=min(H-1,maxs[k,1]);den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
   if abs(den)<1e-9:continue
   X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5);u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den;v=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den;w=1-u-v;dd=u*a[2]+v*b[2]+w*c[2];sub=z[y0:y1+1,x0:x1+1];ok=(u>=-1e-7)&(v>=-1e-7)&(w>=-1e-7)&(dd>sub);sub[ok]=dd[ok]
 return z
def inside(p,t):
 a,b,c=t;v=b-a;w=c-a;q=p-a;den=(v@v)*(w@w)-(v@w)**2
 if den<1e-24:return False
 s=((w@w)*(q@v)-(v@w)*(q@w))/den;u=((v@v)*(q@w)-(v@w)*(q@v))/den
 return s>=-1e-8 and u>=-1e-8 and s+u<=1+1e-8
def witness(a,b):
 out=[]
 for x,y in [(a,b),(b,a)]:
  n=np.cross(y[1]-y[0],y[2]-y[0]);n/=np.linalg.norm(n);s=(x-y[0])@n
  for i,j in [(0,1),(1,2),(2,0)]:
   if s[i]*s[j]>=0:continue
   q=x[i]+(x[j]-x[i])*s[i]/(s[i]-s[j])
   if inside(q,y):out.append(q)
 if len(out)>1:out.append(np.mean(out,axis=0))
 return out
def near(m,pairs,yaw,z):
 out=set()
 for key in sorted(pairs):
  n,o,a,b=key;p,f=m[n];q,h=m[o];ww=witness(p[f[a]],q[h[b]])
  if not ww:continue
  for x,y,d in project(np.asarray(ww),yaw):
   u,v=int(np.floor(x)),int(np.floor(y))
   if 1<=u<W-1 and 1<=v<H-1:
    a=z[v-1:v+2,u-1:u+2];a=a[np.isfinite(a)]
    if len(a) and np.min(np.abs(a-d))<=.0025:out.add(key);break
 return out
def feat(t,p,roi):
 t=t&roi;p=p&roi;a=(t&p).sum();u=(t|p).sum()
 return {'target_pixels':int(t.sum()),'predicted_pixels':int(p.sum()),'iou':float(a/max(1,u)),'recall':float(a/max(1,t.sum())),'missing_pixels':int((t&~p).sum()),'extra_pixels':int((p&~t).sum())}
def source_metrics():
 W,H=295,374;A=[0,45,90,180,-90,-45];raw={i:np.asarray(Image.open(D/f'actual-{i}-current-crossings.png').convert('RGB')) for i in (B,C)}
 def crop(i,j,r):return raw[i][r*H:(r+1)*H,j*W:(j+1)*W]
 def mask(i,j):return np.max(abs(crop(i,j,2).astype(int)-[210,210,208]),axis=2)>9
 def warm(a):
  r,g,b=a.astype(float).transpose(2,0,1);return (r-b>14)&(r-g>3)&(r>135)&(g>110)
 def fill_small(m):
  holes=ndimage.binary_fill_holes(m)&~m;l,n=ndimage.label(holes);cs=np.bincount(l.ravel());small=np.flatnonzero((cs>0)&(cs<=16));return m|np.isin(l,small[small!=0])
 ss=.002*H/.92;M=np.array([[ss,0,W/2-230*ss],[0,ss,H/2-(1.789-1.475)*H/.92-53*ss]],float)
 src=np.asarray(Image.open(O/'body-f599-crop.png').convert('RGB'));m=ndimage.binary_closing(warm(src),iterations=2);l,n=ndimage.label(m);c=np.bincount(l.ravel());c[0]=0;m=fill_small(l==c.argmax())
 warp=lambda m,aff:cv2.warpAffine(m.astype(np.uint8),aff,(W,H),flags=cv2.INTER_NEAREST).astype(bool)
 tm=warp(m,M);Y,X=np.indices((H,W));sx=(X-M[0,2])/ss;sy=(Y-M[1,2])/ss
 regions={'rear_full':np.ones_like(tm,bool),'rear_lower':Y>=194,'rear_U3_root_local':(sx>=100)&(sx<=155)&(sy>=215)&(sy<=270)}
 rows={i:{n:feat(tm,mask(i,3),r)for n,r in regions.items()}for i in (B,C)}
 side_obs={559:{'yaw':90,'nose':[155,166],'polygon':[[209,175],[300,150],[307,185],[319,216],[333,242],[346,272],[355,297],[358,324],[351,351],[339,377],[329,398],[314,419],[302,435],[296,432],[285,420],[282,400],[274,374],[266,366],[258,346],[261,324],[269,307],[270,287],[264,268],[253,248],[239,232],[224,219],[215,206],[212,190]]},659:{'yaw':-90,'nose':[286,158],'polygon':[[140,150],[137,175],[127,202],[112,231],[99,260],[92,290],[93,320],[99,348],[104,377],[116,403],[120,390],[134,372],[143,380],[156,376],[166,367],[171,344],[172,315],[177,283],[181,258],[190,230],[205,210],[213,187],[222,166]]}}
 sc=H/.92
 for f,r in side_obs.items():
  s=np.asarray(Image.open(O/f'body-f{f}-crop.png').convert('RGB'));poly=np.zeros(s.shape[:2],np.uint8);cv2.fillPoly(poly,[np.asarray(r['polygon'],np.int32)],1);m=fill_small(ndimage.binary_closing(warm(s)&(poly>0),iterations=2)&(poly>0))
  ang=np.deg2rad(r['yaw']);right=np.array([np.cos(ang),0,-np.sin(ang)]);p=np.asarray([0,1.56690598,.1333563]);pr=np.array([W/2+p@right*sc,H/2-(p[1]-1.475)*sc]);shift=pr-np.array(r['nose'])*ss;aff=np.array([[ss,0,shift[0]],[0,ss,shift[1]]]);tm=warp(m,aff);rgn=Y>=round(ss*175+shift[1])
  for i in (B,C):rows[i][f'side_{f}']=feat(tm,mask(i,2 if r['yaw']>0 else 4),rgn)
 pixelrows=[]
 for j,yaw in enumerate(A):
  m,n=mask(B,j),mask(C,j);pixelrows.append({'yaw':yaw,'silhouette_IoU':float((m&n).sum()/(m|n).sum()),'raw_full_clay_changed_rgb':int(np.any(crop(B,j,2)!=crop(C,j,2),2).sum()),'close_color_changed_rgb':int(np.any(crop(B,j,0)!=crop(C,j,0),2).sum()),'opaque_head_px_before':int((crop(B,j,4)==[234,20,59]).all(2).sum()),'opaque_head_px_after':int((crop(C,j,4)==[234,20,59]).all(2).sum())})
 return rows,pixelrows
def main():
 arms={i:load(D/f'willow-segmented-{i}-fixed-pigment.glb') for i in (B,C)};head=load(D/'head.glb')
 assert list(arms[B])==list(arms[C]);assert len(head)==15
 assert sum(len(f) for p,f in arms[B].values())==18216
 for k in arms[B]:
  p,f=arms[B][k];q,h=arms[C][k];assert np.array_equal(f,h)
  assert np.array_equal(p[1:],q[1:]) if k==target else np.array_equal(p,q)
 s0,x0,h0,t0=physical(arms[B],head);s1,x1,h1,t1=physical(arms[C],head)
 tar=lambda a:{k for k in a if set(k[:2])=={target,host}}
 tx0=tar(x0);tx1=tar(x1);print('strict actual',len(s0),len(x0),len(h0),'->',len(s1),len(x1),len(h1),'target',len(tx0),len(tx1),flush=True)
 r0,a0,n0,tur0,e0=topology(arms[B][target]);r1,a1,n1,tur1,e1=topology(arms[C][target]);fan=np.arange(12);collar=[e for e,faces in e0.items() if len(faces)==2 and any(v[0]<12 for v in faces)]
 d=np.einsum('ij,ij->i',n0[fan],n1[fan]);rt=a1[fan]/a0[fan];addedturns=[e for e in collar if tur0[e]<=90<tur1[e]]
 local={'fan_min_normal_dot':float(d.min()),'fan_min_area_ratio':float(rt.min()),'fan_turn_before':stats([tur0[e]for e in collar]),'fan_turn_after':stats([tur1[e]for e in collar]),'new_over90_edges':[list(e)for e in addedturns]}
 q,f=arms[C][host];T=q[f];u=arms[C][target][0];v=arms[B][target][0]
 attach={'root_delta_mm':float(np.linalg.norm(u[0]-v[0])*1000),'root_surface_gap_before_mm':closest(v[0],T)[3]*1000,'root_surface_gap_after_mm':closest(u[0],T)[3]*1000,'new_root_winding':winding(u[0],T),'first_ring_max_abs_parent_winding':max(abs(winding(z,T))for z in u[1:13]),'all_other_positions_exact':True}
 vis={B:set(),C:set()};view=[]
 for yaw in YAW:
  z0=depth(arms[B],yaw);z1=depth(arms[C],yaw);a=np.isfinite(z0);b=np.isfinite(z1);iou=float((a&b).sum()/(a|b).sum())
  u0=near(arms[B],x0,yaw,depth(head,yaw,z0.copy()));u1=near(arms[C],x1,yaw,depth(head,yaw,z1.copy()));vis[B]|=u0;vis[C]|=u1
  view.append({'yaw':yaw,'silhouette_IoU':iou,'mask_pixel_delta':int((a^b).sum()),'near_before':len(u0),'near_after':len(u1),'target_near_before':len(tar(u0)),'target_near_after':len(tar(u1))});print(view[-1],flush=True)
 rows,pixels=source_metrics()
 prior=json.loads((D/'G30-G42-source-curl-comparison-receipt.json').read_text())['metrics']['G42']
 for k in ('rear_full','rear_lower','side_559','side_659'):
  assert abs(prior[k]['iou']-rows[B][k]['iou'])<1e-12,(k,prior[k],rows[B][k])
 gate={
 'target_strict_clear':len(tx0)==32 and len(tx1)==0,
 'unrelated_pair_ids_exact':x1-tx1==x0-tx0 and s1==s0 and h0==h1==set(),
 'complete_topology':len(t1)==29 and all(v['volume']>0 and not (v['open'] or v['nonmanifold'] or v['wrong_winding'] or v['degenerate']) for v in t1.values()),
 'root_attachment':attach['root_delta_mm']<=25 and attach['root_surface_gap_after_mm']<=.01 and abs(attach['new_root_winding'])<1e-5 and attach['first_ring_max_abs_parent_winding']<1e-5,
 'fan_quality':local['fan_min_normal_dot']>=0 and local['fan_min_area_ratio']>=.1 and not local['new_over90_edges'],
 'source_nonregression':all(rows[C][k]['iou']>=rows[B][k]['iou']-.005 for k in ('rear_full','rear_lower','side_559','side_659')) and all(rows[C][k]['recall']>=rows[B][k]['recall']-.005 for k in ('side_559','side_659')),
 'eight_silhouette_nonregression':min(z['silhouette_IoU'] for z in view)>=.995,
 'target_near_visible_clear_and_no_new':len(tar(vis[B]))==32 and not tar(vis[C]) and not(vis[C]-vis[B])}
 out={'source_glb_sha':sha(D/f'willow-segmented-{B}-fixed-pigment.glb'),'candidate_glb_sha':sha(D/f'willow-segmented-{C}-fixed-pigment.glb'),'head_sha':sha(D/'head.glb'),'physical':{B:{'self':len(s0),'inter':len(x0),'head':len(h0),'target':len(tx0),'topology':t0},C:{'self':len(s1),'inter':len(x1),'head':len(h1),'target':len(tx1),'topology':t1},'removed_exact':sorted(x0-x1),'added_exact':sorted(x1-x0),'new_self':sorted(s1-s0)},'attachment':attach,'fan':local,'eight_actual_binary_raster':view,'near_visible_total':{i:len(vis[i])for i in (B,C)},'source_fixed_view_metrics':rows,'actual_stock_pixels':pixels,'gates':gate,'numeric_pass':all(gate.values())}
 (D/'evaluation.json').write_text(json.dumps(out,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else (_ for _ in ()).throw(TypeError(type(x).__name__)))+'\n');print('local',local,'attachment',attach,'gates',gate,'source metrics',rows,flush=True)
if __name__=='__main__':main()
