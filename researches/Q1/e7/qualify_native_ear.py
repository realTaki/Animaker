"""Actual source-only native anatomical qualification before any target observation or fit.
Original ear shape endpoints tested for physical eligibility; outcome not used as fitting input.
"""
from pathlib import Path
import sys,json,numpy as np,hashlib
D=Path(__file__).resolve().parent;sys.path.insert(0,'${ANIMAKE_HISTORICAL_E20_STUDY}')
from model import Model
from base.qa.strict_crossing_gate import exact,cross_exact
m=Model();g=m.G;P=g['P'];F=g['T'];skin=F[m.componentTI[0]];ears=[F[m.componentTI[i]]for i in (2,3)]
def mesh_report(p,F):
    q=p[F];z=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)
    return {'strictSelf':len(exact(p,F,np.ones(len(F),bool))),'degenerate':int((z<1e-12).sum())}
rr=[]
for k in ['neutral','ears_Large','ears_long']:
    p=P if k=='neutral' else P+g['shapes'][k]
    rr.append({'nativeOriginalKey':k,'earPhysical':[mesh_report(p,f)for f in ears],'earVsMainSkinStrict':[len(cross_exact(p,f,p,skin))for f in ears],'earVsEarStrict':len(cross_exact(p,ears[0],p,ears[1])),'allMainSkinPExact':bool(np.array_equal(p[m.cc[0]['rawVIndices']],P[m.cc[0]['rawVIndices']]))})
out={'sourceFBXSHA':m.rawSHA,'nativeTrianglesPerEar':[len(f)for f in ears],'sourceMainSkinTriangles':len(skin),'sourceNativeOriginalEndpoints':rr,'scope':'Source eligibility original CC0 native stored known ear options, separate head/ear host overlap, no fit or held source render.'}
(D/'source-ear-physical-qualification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
