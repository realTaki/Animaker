"""Read only actual native role sources/semantic part/material domains, no held rendering."""
from pathlib import Path
import json,hashlib,sys,numpy as np
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files={'Willow':Path('${ANIMAKE_NEW_MOTION_STUDY_ROOT}/candidate-native.glb'),'Pilot':Path('${ANIMAKE_PRIOR_PILOT_STUDY}/study/baseline.glb')};expected={'Willow':'cd1b03348927b28fbdb6df03aed0ea5274cd9c11c0d1e9fa23cdb1a76ffb02c0','Pilot':'debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'}
res={}
for role,path in files.items():
 assert sha(path)==expected[role];g=PosedGLB(path);part={p.name:p for p in g.parts()};rows=[];ids=set();names=set()
 for i,k,n,pr in g.surfaces():
  assert i not in ids;ids.add(i) # actual one primitive per native mesh node
  name=g.nodes[i].get('name','');assert name and name not in names;names.add(name)
  mat=g.doc['materials'][pr.get('material',0)];alpha=mat.get('alphaMode','OPAQUE');assert alpha=='OPAQUE'
  if role=='Willow':
   if i==322:group='skin'
   elif i in [327,330]:group='ear'
   elif i in [328,329,331,332]:group='authored-detail'
   elif i in [323,324,325]:group='mouth'
   elif i in [326,351]:group='authored-detail'
   elif 333<=i<=350:group='optical'
   elif i>=352:group='authored-detail'if any(x in name.lower()for x in ['ink','glint'])else 'hair'
   else:group='context'
  else:
   if i==196:group='skin'
   elif i in [193,194]:group='hair'
   elif i==55:group='authored-detail'
   elif 56<=i<=83:group='optical'
   else:group='context'
  rows.append({'nativeNode':i,'nativeName':name,'partName':n,'ownerID':i+1,'group':group,'protected':group in ['optical','mouth','authored-detail'],'actualT':len(part[n].triangles),'actualV':len(part[n].points),'originalAlphaMode':alpha,'originalDoubleSided':bool(mat.get('doubleSided',False)),'originalHasBaseColorTexture':bool(mat.get('pbrMetallicRoughness',{}).get('baseColorTexture'))})
 face=next(p for p in part.values() if p.name==('Explicit low polygon head/0'if role=='Willow'else 'Face/0'));a=face.points;lo=a.min(0);hi=a.max(0);H=hi[1]-lo[1];center=(lo+hi)/2
 res[role]={'path':str(path),'sha256':sha(path),'actualNativePrimitiveRows':len(rows),'allActualAlphaOpaque':True,'actualSkinSourceBBoxM':[lo.tolist(),hi.tolist()],'actualHeadSkinHeightM':float(H),'actualFixedHeadCameraTargetM':center.tolist(),'nativePilotMouthIndependentOwner':'unknown; Face mesh combined native lip pigment/relative Lips_part'if role=='Pilot'else 'native separate rim/cavity/tooth parts','actualSemanticGroups':rows}
out={'scope':'Native source read only; exact native material OPAQUE and per-node owner identities; actual current head skin bbox measured from native rest, not held. Source user-owned exact current roles; no artist ground truth inferred. All source parts retained in context.','roles':res,'historicalGenericSource':{'path':str(R/'researches/Q10/e3/run.py'),'sha256':sha(R/'researches/Q10/e3/run.py'),'actualOriginalThresholds':{'depthFractionH':.01,'normalDegrees':50,'trueDepthFraction':.02,'falseAllowedDepthFraction':.005,'widthOutputPx':2,'oversample':2}}}
(D/'source-qualification.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:{a:v for a,v in z.items()if a!='actualSemanticGroups'}for k,z in res.items()})
