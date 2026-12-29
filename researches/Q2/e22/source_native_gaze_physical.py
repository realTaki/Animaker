"""Eligibility: inspect original native gaze function endpoints, no source target view or fit."""
import sys,json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;sys.path.insert(0,'${ANIMAKE_HISTORICAL_E20_STUDY}')
from model import Model
from base.qa.strict_crossing_gate import exact,cross_exact
m=Model();skin=m.orig if hasattr(m,'orig')else m
P=m.P;g=m.G;F=m.allF
grp=[F[np.concatenate([m.componentTI[i]for i in h])]for h in ([13,17],[14,18])]
host=F[np.concatenate([m.componentTI[i]for i in [0,8,9]])]
rr=[]
for k in ['neutral','PUPIL_right','PUPIL_left','PUPIL_top','PUPIL_under']:
    p=P if k=='neutral'else P+g['shapes'][k];a=[]
    for f in grp:
        t=p[f];ar=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
        a.append({'selectedOpticalSelfStrict':len(exact(p,f,np.ones(len(f),bool))),'selectedOpticalDegenerate':int((ar<1e-12).sum()),'actualOpticalHostStrict':len(cross_exact(p,f,p,host))})
    q={'key':k,'actualEyeGroups':[len(f)for f in grp],'originalActualGeometryPhysical':a,'mainSkinPreserved':bool(np.array_equal(p[m.cc[0]['rawVIndices']],P[m.cc[0]['rawVIndices']]))}
    rr.append(q);print(q)
out={'actualSourceFBXSHA':m.rawSHA,'nativeOriginalOpticalGroups':[[13,17],[14,18]],'sourceHostGroups':[0,8,9],'nativeAuthorSourceStates':rr,'scope':'Actual source eligibility original native author key endpoints, selected near/far optics and actual skin/lash support only (actual source intentional layers). No target acquisition, fit or held source image.'}
(D/'source-native-gaze-physical-qualification.json').write_text(json.dumps(out,indent=2))
