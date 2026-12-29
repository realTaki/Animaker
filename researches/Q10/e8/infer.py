"""Image-only A/B inference. Imports no native source, truth or mesh."""
import sys,time,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from common import S,Y,LIGHT,CHECK,unit,srgb2lin,toRGB
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(split):
 st=time.monotonic();obs=D/'observed'/split;out=D/'predictions'/split;out.mkdir(parents=True,exist_ok=True);receipt=json.load(open(obs/'receipt.json'));assert np.allclose(receipt['lights'],LIGHT,atol=0,rtol=0);details=[]
 for k,r in enumerate(receipt['views']):
  for p,h in r['observed_file_hashes'].items():assert sha(obs/p)==h
  target=np.asarray(Image.open(obs/f'v{k}-target.png'));mask=target>0;inp=np.asarray([np.asarray(Image.open(obs/f'v{k}-light{j}.png'))[mask]for j in range(len(LIGHT))]).transpose(1,0,2);C=srgb2lin(inp/255);Ya=C@Y
  # A image edge score per pair later derived from the exact complete same seven observed linear luminance arrays.
  yn=np.zeros((S,S,len(LIGHT)),dtype='f4');yn[mask]=Ya
  active=Ya>=.0015;code=(active*(1<<np.arange(len(LIGHT)))).sum(1);nn=np.zeros((len(C),3));rho=np.zeros_like(nn);good=np.zeros(len(C),bool);rankfail=conffail=resfail=0
  for pat in np.unique(code):
   sel=code==pat;use=(pat&(1<<np.arange(len(LIGHT))))>0
   if use.sum()<4 or np.linalg.matrix_rank(LIGHT[use])<3:rankfail+=int(sel.sum());continue
   if np.linalg.cond(LIGHT[use])>5:conffail+=int(sel.sum());continue
   # unknown luminance albedo*normal vector from same observed pixels
   g=Ya[sel][:,use]@np.linalg.pinv(LIGHT[use]).T;al=np.linalg.norm(g,axis=1);n=unit(g);c=np.maximum(n@LIGHT.T,0);pred=al[:,None]*c;ma=np.sqrt(np.mean((pred-Ya[sel])**2,axis=1));coef=np.einsum('nl,nlc->nc',c,C[sel])/np.maximum((c*c).sum(1),1e-30)[:,None];rc=np.sqrt(np.mean((coef[:,None,:]*c[:,:,None]-C[sel])**2,axis=(1,2)))
   valid=(al>=.002)&(al<=1.02)&(n[:,2]>=-.02)&(ma<=.0025+.04*Ya[sel].max(1))&np.isfinite(coef).all(1)&(coef>=0).all(1)&(coef<=1.02).all(1)&(rc<=.0025+.04*C[sel].max((1,2)))
   i=np.flatnonzero(sel);nn[i[valid]]=n[valid];rho[i[valid]]=coef[valid];good[i[valid]]=True;resfail+=int((~valid).sum())
  NN=np.zeros((S,S,3),'f4');NN[mask]=nn;RR=NN.copy();RR[mask]=rho;vv=np.zeros((S,S),bool);vv[mask]=good
  checks=[]
  for j,light in enumerate(CHECK):
   z=np.full((S,S,3),247,'u1');z[vv]=toRGB(RR[vv]*np.maximum(NN[vv]@light,0)[:,None]);p=out/f'v{k}-pred-check{j}.png';Image.fromarray(z).save(p);checks.append(sha(p))
  p=out/f'v{k}-inference.npz';np.savez_compressed(p,A_luminance=yn,B_normals=NN,B_albedo=RR,B_valid=vv,target=target)
  details.append({'index':k,'source_original_target_pixels':int(mask.sum()),'B_valid_pixels':int(vv.sum()),'per_mass':{str(j):{'original_visible_px':int((target==j).sum()),'valid_B_px':int(((target==j)&vv).sum()),'coverage':float(((target==j)&vv).sum()/max((target==j).sum(),1))}for j in (3,4)},'B_rankfail':rankfail,'B_condition_fail':conffail,'B_residual_or_other_fail':resfail,'A_B_predictor_sha256':sha(p),'B_check_prediction_sha256':checks})
  print(split,k,details[-1]['per_mass'],flush=True)
 overall=sum(x['B_valid_pixels']for x in details)/max(1,sum(x['source_original_target_pixels']for x in details));d={'split':split,'views':details,'actual_image_only_seconds':time.monotonic()-st,'aggregate_B_coverage':overall};(out/'receipt.json').write_text(json.dumps(d,indent=2))
if __name__=='__main__':main(sys.argv[1])
