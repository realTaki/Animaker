"""One locked source-guided local return and owner-curve trim transport."""
import copy,json,struct,sys,time
from pathlib import Path
import numpy as np
from common import *
repo,wd,src,v1=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB
from render_views import Camera
assert sha(src)==SOURCE_SHA and sha(v1)=='ef211d8fbf46822d19ede5354e0754bd2ddf788a042388abe041f348cac38854'
assert not (wd/'candidate.glb').exists()
for line in (wd/'prereg.sha256').read_text().splitlines():
 h,n=line.split('  ',1);assert sha(wd/n)==h,n
T=time.monotonic();old=PosedGLB(src);base=PosedGLB(v1);A=native_surfaces(old);B=native_surfaces(base)
obs=json.loads((wd/'observation.json').read_text());o=json.loads((wd/'central-observations.json').read_text())
assert sha(repo/obs['source_path'])==obs['source_sha256']==o['original_source_sha']
doc=copy.deepcopy(base.doc);blob=bytearray(base.file.bin)
def append(data,kind,attribute,old_index=None):
 data=np.ascontiguousarray(data);q=data.tobytes();off=len(blob);assert off%4==0;blob.extend(q);blob.extend(b'\0'*(-len(blob)%4))
 vi=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=len(q),target=34963 if attribute=='indices'else 34962))
 if old_index is not None:
  a=copy.deepcopy(doc['accessors'][old_index]);a.pop('byteOffset',None)
 else:
  a={'componentType':5126 if data.dtype.kind=='f'else 5123,'count':len(data),'type':kind}
 a['bufferView']=vi
 if attribute=='POSITION':a['min']=data.min(0).tolist();a['max']=data.max(0).tolist()
 elif 'min'in a or 'max'in a:a['min']=data.min(0).tolist();a['max']=data.max(0).tolist()
 i=len(doc['accessors']);doc['accessors'].append(a);return i
def normalize(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def minimal_rotation(u,v):
 u,v=normalize(u),normalize(v);w=np.cross(u,v);d=float(u@v);assert d>-.999
 K=np.array([[0,-w[2],w[1]],[w[2],0,-w[0]],[-w[1],w[0],0]],float)
 return np.eye(3)+K+K@K/(1+d)
def curve(at):
 return at['POSITION'][:408].reshape(24,17,3)[:,-1].astype(float)
def station(P,C):
 a,b=C[:-1],C[1:];v=b-a;t=np.clip(np.einsum('ij,ij->i',P-a,v)/np.einsum('ij,ij->i',v,v),0,1);Q=a+t[:,None]*v
 k=int(np.argmin(np.linalg.norm(P-Q,axis=1)));return k,float(t[k]),Q[k]
hem_rows=[]
for cn,hn in zip(COAT,HEM):
 oa,ba=arrays(old,A[cn][2]),arrays(base,B[cn][2]);C0,C1=curve(oa),curve(ba)
 p0=arrays(old,A[hn][2]);P=p0['POSITION'].astype(float);N=p0['NORMAL'].astype(float);Q=P.copy();M=N.copy();centers=P[:96].reshape(16,6,3).mean(1)
 rows=[]
 for i,c in enumerate(centers):
  k,t,a=station(c,C0);b=(1-t)*C1[k]+t*C1[k+1];R=minimal_rotation(C0[k+1]-C0[k],C1[k+1]-C1[k])
  ids=list(range(i*6,(i+1)*6))+([96]if i==0 else [97]if i==15 else [])
  if not np.array_equal(C0[k:k+2],C1[k:k+2]):
   Q[ids]=(P[ids]-a)@R.T+b;M[ids]=N[ids]@R.T
  rows.append({'ring':i,'ownerSegment':k,'ownerFraction':t,'originalDistanceMm':float(np.linalg.norm(c-a)*1000),'localTangentTurnDeg':float(np.degrees(np.arccos(np.clip(normalize(C0[k+1]-C0[k])@normalize(C1[k+1]-C1[k]),-1,1))))})
 node,pi,p=B[hn];new=doc['meshes'][doc['nodes'][node]['mesh']]['primitives'][pi]
 new['attributes']['POSITION']=append(Q.astype('<f4'),'VEC3','POSITION',p['attributes']['POSITION'])
 new['attributes']['NORMAL']=append(M.astype('<f4'),'VEC3','NORMAL',p['attributes']['NORMAL'])
 hem_rows.append({'owner':cn,'hem':hn,'rings':rows,'maxDisplacementMm':float(np.linalg.norm(Q-P,axis=1).max()*1000)})
# Current body reference: conservative exact slice extrema over all Z (not donor geometry).
parts={p.name:p for p in base.parts()}
def slice_x(part,y):
 q=part.points[part.triangles];X=[]
 for a,b in [(q[:,0],q[:,1]),(q[:,1],q[:,2]),(q[:,2],q[:,0])]:
  hit=((a[:,1]<=y)&(b[:,1]>y))|((b[:,1]<=y)&(a[:,1]>y))
  t=(y-a[hit,1])/(b[hit,1]-a[hit,1]);X.extend((a[hit]+t[:,None]*(b[hit]-a[hit]))[:,0].tolist())
 return np.array(X,float)
def safe_x(y):
 R=[slice_x(parts[k],y)for k in ['leg R/0','shorts R/0']];L=[slice_x(parts[k],y)for k in ['leg L/0','shorts L/0']]
 r,l=np.concatenate(R),np.concatenate(L);assert len(r)and len(l)
 return float(r.max()+o['center_gap_margin_m']),float(l.min()-o['center_gap_margin_m'])
# 2 closed skins, 12 longitudinal rows × 5 transverse stations. Existing material and skin.
ny,nx=12,5
P=np.zeros((2,ny,nx,3),float);J=np.zeros((2,ny,nx,4),'<u2');W=np.zeros((2,ny,nx,4),float);W[...,0]=1;J[...,0]=1
uu=np.linspace(0,1,nx);owner_arrays=[arrays(base,B[n][2])for n in COAT];seam=[]
def dense(j,w):
 x=np.zeros(len(doc['skins'][0]['joints']),float)
 for a,b in zip(j,w):x[a]+=b
 return x
def packed(x):
 ids=np.flatnonzero(x>1e-12);assert len(ids)<=4; j=np.zeros(4,'<u2');w=np.zeros(4,float);j[:len(ids)]=ids;w[:len(ids)]=x[ids];return j,w
for k,station_id in enumerate(o['owner_top_rows_native']):
 i=station_id*17+16
 for layer in range(2):
  idx=[sorted([i,408+i],key=lambda ii:-at['POSITION'][ii,2])[layer] for at in owner_arrays]
  pp=[at['POSITION'][ii]for at,ii in zip(owner_arrays,idx)]
  ww=[dense(at['JOINTS_0'][ii],at['WEIGHTS_0'][ii])for at,ii in zip(owner_arrays,idx)]
  for col,u in enumerate(uu):
   P[layer,k,col]=(1-u)*pp[0]+u*pp[1]
   J[layer,k,col],W[layer,k,col]=packed((1-u)*ww[0]+u*ww[1])
  # Exact owner endpoints, preserving joint slot order as well as weighted map.
  for side,col in [(0,0),(1,nx-1)]:
   at=owner_arrays[side];ii=idx[side];P[layer,k,col]=at['POSITION'][ii];J[layer,k,col]=at['JOINTS_0'][ii];W[layer,k,col]=at['WEIGHTS_0'][ii]
   seam.append({'layer':layer,'row':k,'col':col,'owner':COAT[side],'ownerVertex':int(ii),'panelVertex':int(layer*ny*nx+k*nx+col)})
half=o['thickness_m']/2
def putrow(i,x,y,z):
 for layer,sgn in enumerate([1,-1]):
  P[layer,i,:,0]=x;P[layer,i,:,1]=y;P[layer,i,:,2]=z+sgn*half
# Root transition behind shorts. Its profile is assumed geometry, not observed.
putrow(2,np.linspace(-.005,.005,nx),.895,-.095)
cams=[camera(obs,j,obs['raster_rects'][j],Camera)for j in [0,3]]
def source_x(j,px):
 rect=obs['raster_rects'][j];cam,ppm=cams[0 if j==0 else 1];x0=cam(np.zeros((1,3)))[0,0]+rect[0];return (px-x0)/ppm*(1 if j==0 else -1)
def source_y(j,py):
 rect=obs['raster_rects'][j];cam,ppm=cams[0 if j==0 else 1];y0=cam(np.zeros((1,3)))[0,1]+rect[1];return (y0-py)/ppm
rows=[]
for k,q in enumerate(o['construction_rows'],3):
 yy=q['source_y'];y=float(np.mean([source_y(j,yy)for j in [0,3]]));sx=safe_x(y)
 if q['rear'] is None:want=(0,.008);scope='upper inferred bridge (occluded)'
 else:
  a=sorted(source_x(0,x)for x in q['front']);b=sorted(source_x(3,x)for x in q['rear']);want=(max(a[0],b[0]),min(a[1],b[1]));scope='intersection of independently visible reference gray spans'
 lo,hi=max(want[0],sx[0]),min(want[1],sx[1]);assert hi-lo>.003,(q,y,want,sx)
 x=np.linspace(lo,hi,nx);z=-.014+.004*np.sin(2*np.pi*uu)*min(1,(hi-lo)/.055)
 if k==3:z=-.028+.001*np.sin(2*np.pi*uu)
 putrow(k,x,y,z);rows.append({'row':k,'sourceY':yy,'physicalY':y,'wantedX':list(want),'conservativeSafeX':list(sx),'chosenX':[lo,hi],'zRange':[float(z.min()),float(z.max())],'scope':scope})
assert len(rows)==8 and k==10
# Source-observed asymmetrical lower hem. Use last visible span, ensure each
# point inside conservative physical native between-leg gap at its own elevation.
yy=np.array([np.mean([source_y(j,py)for j in [0,3]])for py in o['bottom_source_y_across_R_to_L']])
x=P[0,10,:,0].copy()
for i,yi in enumerate(yy):
 lo,hi=safe_x(yi);x[i]=np.clip(x[i],lo,hi)
assert np.all(np.diff(x)>0)and np.all(yy<P[0,10,:,1])
putrow(11,x,yy,-.014+.004*np.sin(2*np.pi*uu))
# outward winding (front screen facing +Z, rear opposite).
N0=ny*nx;F=[]
for k in range(ny-1):
 for j in range(nx-1):
  a=k*nx+j;b=a+1;c=a+nx;d=c+1
  F.extend([(a,c,b),(b,c,d),(N0+a,N0+b,N0+c),(N0+b,N0+d,N0+c)])
# Front directed border, reverse to create outward side walls with shared edges.
loop=list(range(nx-1,-1,-1))+[k*nx for k in range(1,ny)]+list(range((ny-1)*nx+1,ny*nx))+[k*nx+nx-1 for k in range(ny-2,0,-1)]
for a,b in zip(loop,loop[1:]+loop[:1]):F.extend([(b,a,N0+a),(b,N0+a,N0+b)])
P=P.reshape(-1,3).astype('<f4');J=J.reshape(-1,4);W=W.reshape(-1,4).astype('<f4');F=np.asarray(F,'<u2')
assert P.shape==(120,3)and F.shape==(236,3)and np.max(np.abs(W.sum(1)-1))<1e-6
area=np.cross(P[F[:,1]].astype(float)-P[F[:,0]],P[F[:,2]].astype(float)-P[F[:,0]])
assert np.min(np.linalg.norm(area,axis=1))>1e-10
vol=float(np.einsum('ij,ij->i',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()/6)
assert vol>0,vol
N=np.zeros_like(P,dtype=float)
for j in range(3):np.add.at(N,F[:,j],area)
N=normalize(N).astype('<f4');UV=np.tile(np.stack(np.meshgrid(uu,np.linspace(0,1,ny)),axis=-1).reshape(-1,2),(2,1)).astype('<f4')
assert doc['materials'][11]['name']=='CoatInner'
at={k:append(a,typ,k)for k,a,typ in [('POSITION',P,'VEC3'),('NORMAL',N,'VEC3'),('TEXCOORD_0',UV,'VEC2'),('JOINTS_0',J,'VEC4'),('WEIGHTS_0',W,'VEC4')]}
ind=append(F.reshape(-1),'SCALAR','indices');mi=len(doc['meshes']);doc['meshes'].append({'name':'central coat return','primitives':[{'attributes':at,'indices':ind,'material':11}]})
ni=len(doc['nodes']);doc['nodes'].append({'name':'central coat return','mesh':mi,'skin':0,'extras':{'authored_part':'central coat return','rig_region':'hips+coat seam','scope':'source-visible gray drape; inferred depth'}})
doc['scenes'][doc.get('scene',0)]['nodes'].append(ni)
doc['buffers'][0]['byteLength']=len(blob)
j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*(-len(j)%4)
d=struct.pack('<4sIII4s',b'glTF',2,28+len(j)+len(blob),len(j),b'JSON')+j+struct.pack('<I4s',len(blob),b'BIN\0')+blob
out=wd/'candidate.glb';out.write_bytes(d)
r={'sourceSHA':sha(src),'v1SHA':sha(v1),'candidateSHA':sha(out),'axisAndThickness':'existing y-up world; top exact owner endpoints; inferred depth -14mm lower with 4mm local fold; 2.4mm thickness','panelV':len(P),'panelT':len(F),'signedVolumeM3':vol,'conservativeSourceRows':rows,'bottomPointsXY':P[55:60,:2].tolist(),'seam':seam,'hemTransport':hem_rows,'elapsed_s':time.monotonic()-T}
(wd/'build.json').write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+'\n');print('built',sha(out),r['elapsed_s'],flush=True)
