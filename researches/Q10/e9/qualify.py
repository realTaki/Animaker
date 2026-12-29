"""Source qualification only: actual native opaque camera and direct caster support.
No A/B rule executed, no held capture or scores."""
import json,time,hashlib
from pathlib import Path
import numpy as np
from native import D,Q,S,prepare,observed,brute_witness,PosedGLB
rec=json.load(open(D/'previous-rest-native-receipt.json'));src=Path('${ANIMAKE_PRIOR_OUTLINE_STUDY}/qualify-render');out={}
for k in rec['records']:
 c=k['sourceCase'];role=c['role'];s=Q['roles'][role];assert S(s['path'])==s['sha256']==rec['inputSHA256'][role]
 a=src/(c['id']+'.npz');assert S(a)==rec['actualFrameNPZSHA256'][c['id']]
 work=D/'qualification-private'/role
 p=prepare(PosedGLB(s['path']),s,c,k['actualCamera'],[-.8,1.5,2],work)
 _,rows,val,truth,hair,m=observed(work,s,k['actualCamera'],a)
 w=brute_witness(work,k['actualCamera'],p,rows,val,truth,hair,s)
 g=bool(m['actualNativeAlignedRatio']>=.99 and m['actualDirectHairOwnedShadowPx']>=100 and m['actualDirectUnshadowedPx']>=1000 and all(x['exactShadowMatch']and x['actualSourceOwnerMatch']and (x['actualRayHitDepthDeltaMm'] is None or x['actualRayHitDepthDeltaMm']<=.0001)for x in w))
 out[role]={'actualPriorRestGBufferSHA256':S(a),'actualNativeSourceSHA256':s['sha256'],'actualGeometryAndCamera':p,'actualSupport':m,'actualIndependentBruteRayWitnesses':w,'qualificationPass':g}
 print(role,m,'brute',sum(x['exactShadowMatch']for x in w),len(w),'pass',g,flush=True)
res={'scope':'Actual prior rest native Gbuffer camera align and independent direct native physical shadow support before A/B or held. No assay data used. All opaque native source actual geometry; opaque two-sided cast semantics same for both future arms, camera visibility original material side.','actualRoles':out,'allQualified':all(x['qualificationPass']for x in out.values())}
(D/'qualification.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
print('QUALIFICATION',res['allQualified'],S(D/'qualification.json'))
