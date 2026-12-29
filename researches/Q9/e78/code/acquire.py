"""Isolated original author M source observation acquisition. No raw M field serialized into observations."""
from model import *
import subprocess,time
if __name__=='__main__':
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);A=raw();g=load(A,target=True);q=json.loads((D/'source-qualification.json').read_text());assert attrs(g)==q['actualOriginalNativeAttrs']
 out=D/'observations';out.mkdir(exist_ok=False);private=D/'truth-private';private.mkdir(exist_ok=False);rows={};tr={}
 for k,f in FAMILIES.items():
  d=g['truth'][f['target']];mm=[mask(g,g['P']+d,k,a)for a in train_angles(k)];rec={'actualSourceMaskFiles':[],'actualSourceMaskRawSHA':[],'actualSourceMaskFileSHA':[]}
  for j,m in enumerate(mm):
   p=out/f'{k}-{j}.png';Image.fromarray(m.astype(np.uint8)*255).save(p);rec['actualSourceMaskFiles'].append(p.name);rec['actualSourceMaskRawSHA'].append(ah(m));rec['actualSourceMaskFileSHA'].append(hf(p))
  try:rec['measured']=measure(k,mm);rec['targetMaskStationSupportValid']=True
  except AssertionError:rec['measured']=None;rec['targetMaskStationSupportValid']=False
  rows[k]=rec;tr[k]={'actualOriginalAuthorTargetDPSHA':ah(d),'actualTargetSourceKeyLabel':f['target']}
 wr(private/'source-acquisition-private.json',{'originalSourceNativeFBX':sha(A),'authorSourceTrueFields':tr,'scope':'Private target M authority-only exact hashes after original source mask acquisition; not fit input.'})
 o={'actualOriginalNativeFBXSHA':sha(A),'actualSourceQualificationSHA':hf(D/'source-qualification.json'),'protocolSHA':hf(D/'protocol.md'),'cases':rows,'scope':'Actual source original native author M true target source used only to render two actual fixed calibrated binary silhouette images. No M dP or target geometry in observations. Candidate reads only masks/scalars and known native Slim/N/L calibration.'};wr(out/'acquisition.json',o);print('actual source acquisition',hf(out/'acquisition.json'),[(k,v['measured']['scalarMeanMM']if v['measured']else None)for k,v in rows.items()])
