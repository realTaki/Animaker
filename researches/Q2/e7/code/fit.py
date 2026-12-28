"""Train-only one bounded semantic paint template and original same-index yaw morph GLB."""
from common import *
import copy,base64,io,argparse,time
from scipy.ndimage import distance_transform_edt,map_coordinates
from scipy.interpolate import interp1d
def smooth(t):return np.clip(t,0.,1.)**3*(10-15*np.clip(t,0.,1.)+6*np.clip(t,0.,1.)**2)
def support(x,c):
 return (1-smooth((abs(x[:,0]-c[0])-.030)/.022))*(1-smooth((abs(x[:,1]-c[1])-.031)/.019))*smooth((x[:,2]-.065)/.030)
def field(x,c,cam,param):
 xy=project(x,cam);center=param['center'];dx,dy,sx,sy=param['affine'];d=xy-np.array(center);du=dx+(sx-1)*d[:,0];dv=dy+(sy-1)*d[:,1];a=np.deg2rad(cam['yaw']);right=np.array([np.cos(a),0.,-np.sin(a)])
 return support(x,c)[:,None]*(du[:,None]*S*right+dv[:,None]*S*np.array([0,-1.,0]))
def stats(l):
 y,x=np.where(l>0);assert len(x)>=20
 q=np.array([np.percentile(x,[2,98]),np.percentile(y,[2,98])]);return dict(count=len(x),center=[float(x.mean()),float(y.mean())],span=(q[:,1]-q[:,0]+1).tolist(),bbox=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)])
def source_chart(rgb,l):
 x0,y0,x1,y1=stats(l)['bbox'];im=np.asarray(Image.fromarray(rgb[y0:y1,x0:x1]).resize((96,64),Image.Resampling.BILINEAR));m=np.asarray(Image.fromarray(l[y0:y1,x0:x1]).resize((96,64),Image.Resampling.NEAREST))
 ds=[];colors=[]
 for k in (1,2,3):
  s=m==k
  if s.sum():
   ds.append(distance_transform_edt(s)-distance_transform_edt(~s));ind=distance_transform_edt(~s,return_distances=False,return_indices=True);colors.append(im[ind[0],ind[1]])
  else:ds.append(np.full(m.shape,-200.));colors.append(np.zeros(im.shape,np.uint8))
 return np.array([x0,y0,x1,y1],float),np.array(ds),np.array(colors,float)
def png64(x):
 b=io.BytesIO();Image.fromarray(x).save(b,format='PNG',optimize=True);return base64.b64encode(b.getvalue()).decode()
def paint(templates,yaw):
 yaws=[camera(f)['yaw']for f in (0,50,80)];k=0 if yaw<yaws[1] else 1;t=np.clip((yaw-yaws[k])/(yaws[k+1]-yaws[k]),0,1);t=t*t*(3-2*t);a,b=templates[k:k+2];box=(1-t)*a[0]+t*b[0];dd=(1-t)*a[1]+t*b[1];co=(1-t)*a[2]+t*b[2]
 yy,xx=np.mgrid[:H,:W];x=(xx+.5-box[0])/(box[2]-box[0])*96-.5;y=(yy+.5-box[1])/(box[3]-box[1])*64-.5
 Dd=np.array([map_coordinates(d,[y,x],order=1,mode='constant',cval=-200)for d in dd])
 c=np.argmax(Dd,axis=0);visible=Dd.max(0)>0;id0=np.zeros((H,W,4),np.uint8);rgb=np.zeros_like(id0)
 for k in range(3):
  m=visible&(c==k);id0[m,k]=255;rgb[m,3]=255;id0[m,3]=255
  for b0 in range(3):
   vals=map_coordinates(co[k,:,:,b0],[y,x],order=1,mode='nearest');rgb[m,b0]=np.uint8(np.clip(vals[m]+.5,0,255))
 return {'color':png64(rgb),'id':png64(id0)}
class Append:
 def __init__(self,j,b):self.j=copy.deepcopy(j);self.b=bytearray(b)
 def add(self,x,ty):
  x=np.ascontiguousarray(x,dtype='<f4');assert np.isfinite(x).all();self.b.extend(b'\0'*((-len(self.b))%4));o=len(self.b);self.b.extend(x.tobytes());v=len(self.j['bufferViews']);self.j['bufferViews'].append(dict(buffer=0,byteOffset=o,byteLength=x.nbytes));a=len(self.j['accessors']);self.j['accessors'].append(dict(bufferView=v,componentType=5126,count=int(x.size if ty=='SCALAR' else len(x)),type=ty));return a
 def save(self,p):
  self.b.extend(b'\0'*((-len(self.b))%4));self.j['buffers'][0]['byteLength']=len(self.b);z=json.dumps(self.j,separators=(',',':'),ensure_ascii=False).encode();z+=b' '*((-len(z))%4);p.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(z)+len(self.b))+struct.pack('<II',len(z),0x4e4f534a)+z+struct.pack('<II',len(self.b),0x004e4942)+self.b)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',required=True,type=Path);a=ap.parse_args();out=D/'candidate';assert not out.exists() and not (D/'held').exists();t0=time.monotonic()
 j,b,h=glb(a.source,P['nativeGlbSha256']);M=world(j);target=[P['native']['head']]+P['native']['near'];G={n:geom(j,b,M,n)for n in target};X=G[333]['Pworld'];center=(X.min(0)+X.max(0))/2
 # All source-only training input digests, actual stock screenshot and native loader receipt.
 train=D/'train';rec=json.loads((train/'stock-receipt.json').read_text());assert rec['mode']=='train' and len(rec['sourceActions'])==13
 sheet=np.asarray(Image.open(train/'actual-stock.png').convert('RGB'));assert sheet.shape==(700,840,3)
 ps=[];templates=[];statsrows=[]
 for i,f in enumerate((0,50,80)):
  x=train/f'source-{f:03d}.png';assert sha(x)==P['observation']['trainRasterSHA256'][str(f)]
  source=np.asarray(Image.open(x).convert('RGB'));y=source_label(x,f);rgb=sheet[:H,i*W:(i+1)*W];semantic=ids(sheet[H:,i*W:(i+1)*W]);actual=np.where(semantic<4,semantic,0);sa,sb=stats(actual),stats(y)
  delta=np.clip(np.array(sb['center'])-sa['center'],-7,7);scale=np.clip(np.asarray(sb['span'])/sa['span'],[.68,.70],[1.45,1.30]);pr={'frame':f,'center':sa['center'],'affine':[float(delta[0]),float(delta[1]),float(scale[0]),float(scale[1])]}
  cam=camera(f);raw=max(float(np.linalg.norm(field(g['Pworld'],center,cam,pr),axis=1).max())for g in G.values());rat=min(1.,.012/max(raw,1e-15));pr['affine']=[float(delta[0]*rat),float(delta[1]*rat),float(1+(scale[0]-1)*rat),float(1+(scale[1]-1)*rat)];pr['capScale']=rat;pr['maxUncappedMetres']=raw;ps.append(pr);templates.append(source_chart(source,y))
  statsrows.append(dict(frame=f,source=sb,actualA=sa,actualAClassCounts=np.bincount(actual.ravel(),minlength=4).tolist(),sourceClassCounts=np.bincount(y.ravel(),minlength=4).tolist()))
 out.mkdir();app=Append(j,b);deltas={};meshCounts={}
 for n,g in G.items():
  m0=app.j['meshes'][j['nodes'][n]['mesh']];p0=m0['primitives'][0];old=len(p0.get('targets',[]));assert not old or len(m0['weights'])==old
  oldnames=list(m0.get('extras',{}).get('targetNames',[]));assert len(oldnames)==old
  m0.setdefault('extras',{})['targetNames']=oldnames+[f'Q2e7Yaw{k}'for k in range(3)];m0['weights']=list(m0.get('weights',[]))+[0.,0.,0.]
  x=g['Pworld'];K=g['K'][:,:3,:3];inv=np.linalg.inv(K);skin=g['skin'];head=next(i for i in skin['joints']if j['nodes'][i]['name']=='Head')
  w=support(x,center);active=w>1e-12;wv=g['attrs']['WEIGHTS_0'];assert np.all(np.sum(wv*(g['joints']==head),axis=1)[active]>.999999)
  nworld=unit(np.einsum('vij,vj->vi',np.transpose(inv,(0,2,1)),g['N']));dp=[];dn=[]
  for k,pr in enumerate(ps):
   cam=camera(pr['frame']);u=field(x,center,cam,pr);d=np.einsum('vij,vj->vi',inv,u);J=np.tile(np.eye(3),(len(x),1,1))
   for q in range(3):
    h0=np.zeros(3);h0[q]=1e-5;J[:,:,q]+=(field(x+h0,center,cam,pr)-field(x-h0,center,cam,pr))/(2e-5)
   nt=unit(np.einsum('vij,vj->vi',np.transpose(np.linalg.inv(J),(0,2,1)),nworld));nn=unit(np.einsum('vij,vj->vi',np.transpose(K,(0,2,1)),nt))-g['N']
   d[~active]=0.;nn[~active]=0.;d=d.astype(np.float32);nn=nn.astype(np.float32)
   p0.setdefault('targets',[]).append(dict(POSITION=app.add(d,'VEC3'),NORMAL=app.add(nn,'VEC3')));dp.append(d);dn.append(nn)
  deltas[n]=dp;meshCounts[n]=dict(vertices=len(x),triangles=len(g['F']),changedVertices=int(np.any(np.asarray(dp)!=0,axis=(0,2)).sum()),originalMorphs=old,newMorphs=old+3,maxActualDeltaMetres=max(float(np.linalg.norm(np.einsum('vij,vj->vi',K,d),axis=1).max())for d in dp))
 # Re-pad only affected original weight-channel output arrays. Keep original samplers/accessors and all other channels exact.
 pads=[]
 for ai,old in enumerate(j['animations']):
  new=app.j['animations'][ai]
  for ci,c in enumerate(old['channels']):
   n=c['target']['node']
   if c['target']['path']!='weights' or n not in G:continue
   oldsam=old['samplers'][c['sampler']];cnt=meshCounts[n]['originalMorphs'];assert cnt>0 and oldsam.get('interpolation','LINEAR')=='LINEAR'
   x=arr(j,b,oldsam['output']).reshape(-1,cnt);assert len(x)==len(arr(j,b,oldsam['input']));z=np.c_[x,np.zeros((len(x),3),np.float32)];o=app.add(z,'SCALAR');ns=dict(oldsam,output=o);new['channels'][ci]['sampler']=len(new['samplers']);new['samplers'].append(ns);pads.append(dict(clip=old['name'],node=n,oldWeights=cnt,keys=len(x),oldOutput=oldsam['output'],newOutput=o))
 app.save(out/'C-yaw-native.glb')
 # Build all predetermined viewer painting states only from train templates, independent of held source pixels.
 paintframes={}
 for f in (0,25,35,50,65,72,80):paintframes[f'f{f}']=paint(templates,camera(f)['yaw'])
 paintframes['blink45']=paint(templates,45.)
 for k in range(97):paintframes[f's{k}']=paint(templates,float(k))
 dump(out/'paint-frames-private.json',paintframes)
 dump(out/'fit-receipt.json',dict(scope='Train f0/50/80 only; actual same-index near eye C and B paint chart, no held source access',sourceSHA256=h,trainActualSHA256=sha(train/'actual-stock.png'),trainStockReceiptSHA256=sha(train/'stock-receipt.json'),trainingCrops=P['observation']['trainRasterSHA256'],trainStats=statsrows,control=ps,centerMetres=center.tolist(),meshCounts=meshCounts,weightRepads=pads,candidateSHA256=sha(out/'C-yaw-native.glb'),paintSHA256=sha(out/'paint-frames-private.json'),seconds=time.monotonic()-t0))
 print('FIT',[(p['frame'],p['affine'],p['capScale'])for p in ps], 'candidate',sha(out/'C-yaw-native.glb'),'padded',len(pads),'seconds',time.monotonic()-t0)
if __name__=='__main__':main()
