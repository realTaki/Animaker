"""Source-only neutral native topology and shape sparse-index metadata. No selected target displaced point values or target poses used."""
from pathlib import Path
import sys,zipfile,hashlib,json,collections,numpy as np
import os
R=Path(os.environ['ANIMAKE_Q9E59_REPO']);S=Path(os.environ['ANIMAKE_Q9E59_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q9E59_DEPS'],str(R)]
from donor_probe import FBX,text,mesh_data,components
D=Path(__file__).resolve().parent;Z=S/'private/akane_ver1.0.zip';sha=lambda x:hashlib.sha256(x).hexdigest()
KEYS={'Body':('Shoulder_OFF','UpperArm_OFF','Hand_OFF','Foot_OFF','Toe_OFF','Nail_Off','Nail_Off_M'),'clothes':('arm_cover_off','leg_cover_off','C_jacket_off','sandal_OFF','hairpin_off','legling_OFF','Shoulder_OFF','UpperArm_OFF','Hand_OFF','Foot_OFF','Toe_OFF','Nail_Off')}
with zipfile.ZipFile(Z)as z:
 raw=z.read(next(n for n in z.namelist()if n.endswith('/Q_akane.fbx')));pc=z.read(next(n for n in z.namelist()if n.endswith('/PC_akane.fbx')))
g=mesh_data(raw);gp=mesh_data(pc)
f=FBX(raw);objs={int(x.props[0]):x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};ch=collections.defaultdict(list)
for c in f.tree('Connections').kids:
 if c.name=='C'and len(c.props)>=3 and isinstance(c.props[1],int)and isinstance(c.props[2],int):ch[c.props[2]].append(c.props[1])
parts={}
for k,x in objs.items():
 if x.name!='Model'or text(x.props[1])not in KEYS:continue
 part=text(x.props[1]);q=g[part];cc=components(q['P'],q['F']);rows={}
 ge=next(objs[i]for i in ch[k]if objs[i].name=='Geometry'and text(objs[i].props[2])=='Mesh')
 for j in ch[ge.props[0]]:
  if objs[j].name!='Deformer'or text(objs[j].props[2])!='BlendShape':continue
  for i in ch[j]:
   if objs[i].name!='Deformer':continue
   name=text(objs[i].props[1])
   if name not in KEYS[part]:continue
   shape=next(objs[a]for a in ch[i]if objs[a].name=='Geometry');ix=shape.value('Indexes');assert ix is not None
   # Read authored sparse row identity only, not shape vertex displacement values.
   ac=np.zeros(len(q['P']),bool);ac[ix]=1;cr=[]
   for ii,c in enumerate(cc):
    v=np.array(c['rawVIndices']);n=int(ac[v].sum())
    if n:cr.append({'neutralPositionComponentID':ii,'sourceMetadataRows':n,'allComponentVertices':len(v),'componentT':sum(len(q['F'][k])-2 for k in c['rawFaceIndices'])})
   full=all(a['sourceMetadataRows']==a['allComponentVertices']for a in cr)
   rows[name]={'originalAuthoredSparseIndexRows':len(ix),'sourceMetadataIDsSHA':sha(np.asarray(ix,dtype='<i8').tobytes()),'metadataAnyCornerTriangles':int(ac[q['T']].any(1).sum()),'metadataAllCornerTriangles':int(ac[q['T']].all(1).sum()),'wholeNeutralComponents':bool(full),'components':cr}
 parts[part]={'sourceNeutralV':len(q['P']),'sourceNeutralT':len(q['T']),'sourcePositionComponents':len(cc),'actualNeutralTopologySHA':sha(np.asarray(q['T'],dtype='<i8').tobytes()),'channels':rows}
out={'actualOriginalArchiveSHA':sha(Z.read_bytes()),'actualOriginalQFBXSHA':sha(raw),'actualOriginalPCFBXSHA':sha(pc),'actualOriginalPCSeparatePartCounts':{k:{'V':len(gp[k]['P']),'T':len(gp[k]['T'])}for k in ('C_hairpin','C_legring','C_jacket','C_armcover','C_legcover','C_sandal')},'actualOriginalNeutralAndAuthoredSparseMetadata':parts,'scope':'Original source neutral P/I component incidence plus sparse author shape index roster. Candidate family eligibility from complete original position components only; newly proposed hairpin_off/legling_OFF actual target position deltas not inspected, no target author render or candidate. Prior e56 author jacket/legcover/sandal genuine OFF poses known development context, never fresh held. Partial body controls abstain from whole component removal.'}
(D/'actual-off-support-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print('SHA',sha((D/'actual-off-support-qualification.json').read_bytes()))
for k,a in parts.items():
 print(k,[(n,v['wholeNeutralComponents'],v['originalAuthoredSparseIndexRows'],v['metadataAnyCornerTriangles'],v['metadataAllCornerTriangles'])for n,v in a['channels'].items()])
