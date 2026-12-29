"""Actual authorized source only. Original Akane Q Mobile merged clothing native developer arm_cover_off state; other targets not parsed/rendered."""
from pathlib import Path
import sys,zipfile,tarfile,re,json,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
from io import BytesIO
import os
R=Path(os.environ['ANIMAKE_Q9E56_REPO']);S=Path(os.environ['ANIMAKE_Q9E56_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q9E56_DEPS'],str(R)]
from donor_probe import mesh_data,components
from base.qa.render_views import Camera,raster
D=Path(__file__).resolve().parent;Z=S/'private/akane_ver1.0.zip';sha=lambda x:hashlib.sha256(x).hexdigest()
with zipfile.ZipFile(Z)as z:
 raw=z.read(next(n for n in z.namelist()if n.endswith('/Q_akane.fbx')));tx=z.read(next(n for n in z.namelist()if n.endswith('/EX3_Q.png')));paths={};assets={};fsha={}
 with z.open(next(n for n in z.namelist()if n.endswith('.unitypackage')))as f,tarfile.open(fileobj=f,mode='r|gz')as t:
  for m in t:
   if not m.isfile():continue
   k,_,ext=m.name.partition('/')
   if ext=='pathname'and m.size<4096:paths[k]=t.extractfile(m).read().decode(errors='replace')
   if ext=='asset'and m.size<10000000:
    a=t.extractfile(m).read()
    if a.startswith(b'Kaydara FBX Binary'):fsha[k]=sha(a)
    if a.startswith(b'%YAML')and b'AnimationClip:'in a:assets[k]=a
 qid=next(k for k,v in paths.items()if v.endswith('/Q_akane.fbx'));assert fsha[qid]==sha(raw)
 roster={p.split('/')[-1]:assets[k]for k,p in paths.items()if '/animation/Costume/'in p and k in assets and any(w in p for w in ('C01_armcover','C02_jacket','C03_legcover','C04_sandal'))}
 # Source actual developer states only. Other clips roster/metadata path, no target numeric value accessed.
 dev=roster['C01_armcover_ON.anim'];off=roster['C01_armcover_OFF.anim']
 def fcurves(a):
  t=a.decode();t=t[t.index('m_FloatCurves:'):t.index('m_PPtrCurves:')]
  return { (re.search(r'attribute: (.+)',b)[1].strip(),re.search(r'path: (.+)',b)[1].strip()):float(re.search(r'value: ([^\n]+)',b)[1])for b in t.split('  - serializedVersion: 2')[1:]}
 assert fcurves(dev)[('blendShape.arm_cover_off','clothes')]==0
 assert fcurves(off)[('blendShape.arm_cover_off','clothes')]==100
 g=mesh_data(raw);b=g['Body'];c=g['clothes'];tex=np.asarray(Image.open(BytesIO(tx)).convert('RGBA'));assert np.all(tex[:,:,3]==255)
 P=np.vstack((b['P'],c['P']));I=np.vstack((b['T'],c['T']+len(b['P'])));U=np.concatenate((b['TU'],c['TU']))
 d=c['shapes']['arm_cover_off'];ac=np.linalg.norm(d,axis=1)>1e-9;activefaces=ac[c['T']].all(1);assert np.array_equal(activefaces,ac[c['T']].any(1))
 cc=components(c['P'],c['F']);rows=[]
 for i,a in enumerate(cc):
  ix=np.asarray(a['rawVIndices']);n=int(ac[ix].sum())
  if n:rows.append({'component':i,'vertices':len(ix),'active':n,'T':sum(len(c['F'][k])-2 for k in a['rawFaceIndices'])})
 assert len(rows)==2 and sum(v['active']for v in rows)==278 and activefaces.sum()==548
 Q=P.copy();Q[len(b['P']):]+=d
 owner=np.r_[np.zeros(len(b['T']),bool),activefaces]
 def draw(p,y,n=448):
  cam=Camera([0,.77,.025],1.66,y,0,(n,n));h,bc,dep=raster(cam(p),I,cam.size,one_sided=False);ok=h>=0;im=np.full((n,n,3),240,np.uint8);uv=np.einsum('ni,nij->nj',bc[ok],U[h[ok]]);xx=np.clip(np.floor(uv[:,0]*tex.shape[1]).astype(int),0,tex.shape[1]-1);yy=np.clip(np.floor((1-uv[:,1])*tex.shape[0]).astype(int),0,tex.shape[0]-1);im[ok]=tex[yy,xx,:3]
  return im,ok&owner[np.maximum(h,0)]
 out=[];board=Image.new('RGB',(4*302+16,65+4*330),'#edf1f6');drawtext=ImageDraw.Draw(board);font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n);drawtext.text((8,9),'Actual author Q/mobile arm-cover ON/OFF (development only)',font=font(21),fill='#263849')
 for j,t in enumerate(('source author ON','source author OFF','ON true native support','OFF true native support')):drawtext.text((8+302*j,40),t,font=font(15),fill='#263849')
 for i,y in enumerate((0,90,-45,45)):
  a,x=draw(P,y);b,y0=draw(Q,y);s=np.any(a!=240,axis=2);t=np.any(b!=240,axis=2);p=a.copy();p[x]=[15,200,225];q=b.copy();q[y0]=[15,200,225]
  dct={'yaw':y,'sourceNativeONVisibleSupportPixels':int(x.sum()),'sourceNativeOFFVisibleSupportPixels':int(y0.sum()),'ordinaryChangedPixelsGT4':int((np.max(abs(a.astype(int)-b.astype(int)),axis=2)>4).sum()),'sourceForegroundXOR':int((s^t).sum())};out.append(dct)
  drawtext.text((8,65+i*330),f'{y:+d}° actual source | visible ON {x.sum()} → OFF {y0.sum()} px',font=font(15),fill='#263849')
  for j,z in enumerate((a,b,p,q)):board.paste(Image.fromarray(z).resize((295,295),Image.Resampling.LANCZOS),(8+j*302,91+i*330))
 board.save(D/'actual-native-Q-armcover-dev-board.jpg',quality=91)
 def area(p):
  a=p[I];return int(np.sum(np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)<=1e-14))
 result={'originalArchiveSHA':sha(Z.read_bytes()),'originalNativeQFBXSHA':sha(raw),'actualEmbeddedUnityFBXByteExact':True,'actualTextureSHA':sha(tx),'textureAlphaOpaque':True,'nativeBodyV':len(g['Body']['P']),'nativeBodyT':len(g['Body']['T']),'nativeMergedClothesV':len(c['P']),'nativeMergedClothesT':len(c['T']),'nativeOriginalConnectedPositionComponents':len(cc),'devActualSourceONClipSHA':sha(dev),'devActualSourceOFFClipSHA':sha(off),'devActualSourceCurveValues':{'ON':fcurves(dev)[('blendShape.arm_cover_off','clothes')],'OFF':fcurves(off)[('blendShape.arm_cover_off','clothes')]},'devActualSourceChangedVertices':int(ac.sum()),'devNativeCompleteSupportTriangles':int(activefaces.sum()),'devActualSourceSupportComponents':rows,'devActualNativeMaxMovementMM':float(np.max(np.linalg.norm(d,axis=1))*1000),'actualSourceDegenerateTrianglesNeutralAndDev':[area(P),area(Q)],'actualDevSourceViews':out,'actualTargetSourceClipRosterMetadata':{k:{'SHA':sha(a),'sourceProperties':re.findall(r'attribute: (.+)',a.decode())}for k,a in roster.items() if not k.startswith('C01')},'actualDevBoardSHA':sha((D/'actual-native-Q-armcover-dev-board.jpg').read_bytes()),'scope':'Actual original Q merged native clothing and actual developer ON/OFF author blendShape curve values only. Other actual target author clips metadata without values, no target observation/fit/render. No Unity/PhysBone parity.'}
 (D/'source-qualification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));print('SHA',sha((D/'source-qualification.json').read_bytes()))
