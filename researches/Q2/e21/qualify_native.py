from pathlib import Path
import sys,json,hashlib,collections,numpy as np,zipfile,io
from PIL import Image
D=Path(__file__).resolve().parent;S=Path('${ANIMAKE_CC0_SOURCE_ROOT}');R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path[:0]=[str(S),str(R)]
from donor_probe import raw_zip,mesh_data,components
raw=raw_zip('Sick_v1.1.zip','Sick.fbx');assert hashlib.sha256(raw).hexdigest()=='320ed1613cef3ff2aba3445ece04839eb4ff9d210a00071d13f809d795a2c074'
G=mesh_data(raw)['Body'];cc=components(G['P'],G['F']);P=G['P'];F=G['T'];ids=[0,3,6,7,8,9,12,13,20,21,26,28,30,31,32,33,34,35,36,37,38,39,40,64]
keys=['Option_Contour_Wide','Option_Contour_Narrow','Option_Jaw_Long','Option_Jaw_Short','Option_Nose_Up','Option_Nose_Down','Eye_Size_Wide','Eye_Size_Narrow','Eye_Position_Up','Eye_Position_Down']
ts=np.r_[0,np.cumsum([len(q)-2 for q in G['F']])];ti={i:np.concatenate([np.arange(ts[q],ts[q+1])for q in c['rawFaceIndices']])for i,c in enumerate(cc)}
print('mat',G['mat']);print('selected mat',[(i,np.unique(G['TM'][ti[i]]).tolist())for i in ids]);print('native skin',cc[0]['loops'])
with zipfile.ZipFile(S/'private/Sick_v1.1.zip')as z:
 rawtex=z.read(next(x for x in z.namelist()if x.endswith('/Face_Color.png')))
tex=np.asarray(Image.open(io.BytesIO(rawtex)).convert('RGBA'));print('texture',tex.shape,hashlib.sha256(rawtex).hexdigest(),np.percentile(tex[:,:,3],[0,25,50,75,100]))
rows=[]
for k in keys:
 v=G['shapes'][k];z=np.linalg.norm(v,axis=1);s=[]
 for i,c in enumerate(cc):
  a=z[c['rawVIndices']]
  if a.max()>1e-8:s.append((i,int((a>1e-8).sum()),float(a.max()*1000)))
 rows.append({'key':k,'maxDeltaMM':float(z.max()*1000),'actualComponentSupport':s})
 print(k,rows[-1])
q={'sourceFBXSHA':hashlib.sha256(raw).hexdigest(),'sourceFaceAtlasSHA':hashlib.sha256(rawtex).hexdigest(),'nativeSkinLoops':cc[0]['loops'],'actualNativeComponents':len(cc),'nativeSkinT':cc[0]['tri'],'nativeSkinV':cc[0]['rawV'],'selectedComponents':ids,'selectedT':sum(cc[i]['tri']for i in ids),'actualMorphIdentityFamilies':rows,'actualMaterialLabels':G['mat'],'scope':'Sick original CC0 native source prior, posterior incomplete, selected anterior scope. No fit or true author states acquired.'}
(D/'results/native-identity-qualification.json').write_text(json.dumps(q,indent=2,ensure_ascii=False))
