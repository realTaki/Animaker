from donor_probe import *
import re
from scipy.spatial import cKDTree
def tri_of(g,comp):
 return np.array([[q[0],q[j],q[j+1]]for i in comp['rawFaceIndices'] for q in [g['F'][i]] for j in range(1,len(q)-1)])
def boundary_data(P,F):
 es=collections.Counter(tuple(sorted((int(a),int(b))))for f in F for a,b in zip(f,np.roll(f,-1)))
 bd=[k for k,v in es.items()if v==1];c=union_map(len(P),bd);v=np.unique(np.ravel(bd));ls=[]
 for k in np.unique(c[v]):
  vv=v[c[v]==k];q=P[vv];ls.append({'edges':sum(c[a]==k for a,b in bd),'V':len(vv),'center':q.mean(0).tolist(),'width':np.ptp(q,axis=0).tolist(),'range':np.array([q.min(0),q.max(0)]).tolist(),'ids':vv})
 return sorted(ls,key=lambda a:a['center'][1],reverse=True)
def section(P,T,axis,value):
 p=P[T];a=p[:,[0,1,2]];b=p[:,[1,2,0]];u=(a[:,:,axis]-value);v=(b[:,:,axis]-value)
 q0=(u<=0)&(v>=0)|(u>=0)&(v<=0);q0&=np.abs(v-u)>1e-14
 ai=a[q0];bi=b[q0];uu=u[q0];vv=v[q0];pts=ai-uu[:,None]*(bi-ai)/(vv-uu)[:,None]
 return pts
def compact(c):
 return {k:v for k,v in c.items() if k not in ['rawFaceIndices','rawVIndices','root','loops','mid','bounds']}|{'boundary_loop_count':len(c['loops'])}
def sha_raw(r):return hashlib.sha256(r).hexdigest()
def outname(s):return str(s)
patch,paths=patch_assets()
base=mesh_data(raw_zip('SiroinoSotai_1.0.zip','SiroinoSotai_PC.fbx'))
Bbase=next(iter(base.values()))
base_rings=boundary_data(Bbase['P'],Bbase['F']);R0=base_rings[0]
basePC=R0['center']
r={'source_archive_sha':{p.name:sha(p)for p in (D/'private').glob('*.zip')},'license':{'Akane':'https://booth.pm/ja/items/8861598','Sick':'https://booth.pm/ja/items/8664885','SiroinoSotai':'https://booth.pm/ja/items/8268676','scope':'Creator pages declare CC0 1.0 for supplied original source assets. Referenced VRChat SDK/lilToon etc are excluded. No raw data distributed.'},'patch':{'paths':len(paths),'fbx_sha256':{k:sha_raw(v)for k,v in patch.items()},'counts':{}},'donors':{}}
a1=mesh_data(raw_zip('akane_ver1.0.zip','PC_akane.fbx'));a2=mesh_data(patch['PC_akane.fbx'])
for names,g in a1.items():
 h=a2[names]; r['patch']['counts'][names]={'P_equal':bool(np.array_equal(g['P'],h['P'])),'I_equal':bool(np.array_equal(g['T'],h['T'])),'UV_equal':bool(np.array_equal(g['TU'],h['TU'])),'same_shape_keys':bool(g['shapes'].keys()==h['shapes'].keys()),'changed_shape_count':sum(not np.array_equal(v,h['shapes'][k])for k,v in g['shapes'].items()if k in h['shapes'])}
print('patch delta',r['patch']['counts']['Body'],flush=True)
for name,raw,selected in [('Akane',patch['PC_akane.fbx'],['blink','EYE_close','EYE_close.L','EYE_close.R','EYE_BIG','EYE_UP','A','vrc.v.aa','Tooth_Off','tongue_stick_out','ears_Large','ears_OFF','neck_off','mouth_position_big','PUPIL_right','PUPIL_off','HEAD_nose_Shadow_off','hair_base_OFF']),('Sick',raw_zip('Sick_v1.1.zip','Sick.fbx'),['vrc_blink','eyeBlinkLeft','eyeBlinkRight','Eye_Blink_L','Eye_Blink_R','Eye_Size_Big','Eye_Position_Up','jawOpen','vrc_aa','Mouth_A','Tooth_Top_x','Tongue_PositionFront','tongueOut','Brow_Up_L','Pupil_Big_L','Ear_Big','Ear_x','Ear_Large','Head_NoseHigh','Tooth_Under_x','Option_Contour_Big','Option_Contour_Small','Option_Contour_Wide','Option_Contour_Narrow','Option_Jaw_Wide','Option_Jaw_Narrow','Option_Jaw_Long','Option_Jaw_Short','Option_Nose_Up','Option_Nose_Down','Option_Nose_x','Option_Ear_Elf','Option_Ear_Elf2','Option_Ear_x'])]:
 d=a2 if name=='Akane'else mesh_data(raw);g=d['Body'];P=g['P'];C=components(P,g['F']);CW=components(P,g['F'],True);shell=C[0];S=tri_of(g,shell);vv=shell['rawVIndices'];Q=P[vv];pmin=Q.min(0);pmax=Q.max(0);H=pmax[1]-pmin[1]
 triN=np.linalg.norm(np.cross(P[g['T'][:,1]]-P[g['T'][:,0]],P[g['T'][:,2]]-P[g['T'][:,0]]),axis=1)
 shellN=np.linalg.norm(np.cross(P[S[:,1]]-P[S[:,0]],P[S[:,2]]-P[S[:,0]]),axis=1)
 # Native source topology, no global physical welding. Largest part = skin with integrated sockets and oral cavity.
 # Select actual symmetric ear shells by axis location and T from native observed comp list.
 ears=[i for i,c in enumerate(C)if i>0 and abs(c['mid'][0])>.06 and c['tri']>300]
 if name=='Akane':assert [C[i]['tri']for i in ears]==[336,336]
 else:assert [C[i]['tri']for i in ears]==[974,974]
 # Closed tongue and teeth support assigned from source named shape deltas, not visual assumption.
 active={k:a for k,a in g['shapes'].items()if np.max(np.linalg.norm(a,axis=1))>1e-8}
 controls={}
 for k in selected:
  if k not in g['shapes']:continue
  a=g['shapes'][k];n=np.linalg.norm(a,axis=1);cs=[]
  for i,c in enumerate(C):
   qq=n[c['rawVIndices']]; count=int((qq>1e-8).sum())
   if count:cs.append({'component':i,'T':c['tri'],'changedV':count,'max_mm':float(qq.max()*1000)})
  controls[k]={'movedV':int((n>1e-8).sum()),'max_mm':float(n.max()*1000),'shellV':int((n[vv]>1e-8).sum()),'components':sorted(cs,key=lambda a:-a['max_mm'])}
 norm={ 'source_m':{'height':float(H),'width':float(np.ptp(Q[:,0])),'depth':float(np.ptp(Q[:,2]))},'ratios':{'width/H':float(np.ptp(Q[:,0])/H),'depth/H':float(np.ptp(Q[:,2])/H)},'horizontal_sections':[]}
 for frac in (.2,.3,.4,.5,.6,.7,.8):
  X=section(P,S,1,pmin[1]+H*frac)
  norm['horizontal_sections'].append({'fraction_from_bottom':frac,'width/H':float(np.ptp(X[:,0])/H),'depth/H':float(np.ptp(X[:,2])/H),'anterior_z_relative_center/H':float((X[:,2].max()-(pmin[2]+pmax[2])/2)/H)})
 # True front central sagittal profile. Width at y levels not inferred visible anatomy.
 norm['central_front_profile']=[]
 for frac in (.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9):
  X=section(P,S,0,0.)
  # Use actual triangle plane y=..., then segment crossing X=0. Intersections of triangle with horizontal line.
  at=pmin[1]+H*frac;pts=P[S];f=pts[:,:,1]-at
  ix=np.flatnonzero((f.min(1)<=0)&(f.max(1)>=0));zs=[]
  for ti in ix:
   q=pts[ti];v=q[:,1]-at;r0=[]
   for i,j in ((0,1),(1,2),(2,0)):
    if v[i]*v[j]<=0 and abs(v[i]-v[j])>1e-14:r0.append(q[i]-v[i]*(q[j]-q[i])/(v[j]-v[i]))
   if len(r0)<2:continue
   a,b=r0[0],r0[1]
   if a[0]*b[0]<=1e-30 and abs(a[0]-b[0])>1e-14:zs.append((a-a[0]*(b-a)/(b[0]-a[0]))[2])
   elif abs(a[0])<1e-12 and abs(b[0])<1e-12:zs.extend([a[2],b[2]])
  norm['central_front_profile'].append({'fraction_from_bottom':frac,'front_z_relative_center/H':float((max(zs)-(pmin[2]+pmax[2])/2)/H) if zs else None})
 # Skin counts: distinguish actual weighted joints in head component and per native channels
 we=np.zeros(len(P));num=np.zeros(len(P),int);jn=[]
 for j,ix,w in g['skin']:
  np.add.at(we,ix,w);np.add.at(num,ix,w>1e-8)
  if len(ix):jn.append({'joint':j,'supportV':len(ix),'main_shellV':int(np.isin(ix,vv).sum())})
 # Compare attached Siroino body meshes using a global scale+translation only if topology matches; otherwise no claim.
 b=d['SiroinoSotai_PC'];bp=b['P'];br=boundary_data(bp,b['F'])[0];sr=boundary_data(P,[g['F'][i]for i in shell['rawFaceIndices']]);nr=min(sr,key=lambda q:q['center'][1])
 same=bool(np.array_equal(b['T'],Bbase['T']));res={'original_PC_V':len(Bbase['P']),'native_body_V':len(bp),'native_body_T':len(b['T']),'same_indices_as_original_PC':same}
 if same and bp.shape==Bbase['P'].shape:
  ox=Bbase['P'];s=np.sum((ox-ox.mean(0))*(bp-bp.mean(0)))/np.sum((ox-ox.mean(0))**2);t=bp.mean(0)-s*ox.mean(0);err=np.linalg.norm(bp-(ox*s+t),axis=1)
  res.update({'scale':float(s),'translation':t.tolist(),'max_world_delta_after_similarity_mm':float(err.max()*1000),'median_world_delta_after_similarity_mm':float(np.median(err)*1000)})
 def cleanRing(q):return {k:v for k,v in q.items()if k!='ids'}
 nq=P[nr['ids']];bq=bp[br['ids']];nd=cKDTree(nq).query(bq)[0];bd=cKDTree(bq).query(nq)[0]
 nr0={'base_ring':cleanRing(R0),'native_body_ring':cleanRing(br),'native_head_lowest_loop':cleanRing(nr),'head_minus_body_loop_center_mm':(1000*(np.array(nr['center'])-np.array(br['center']))).tolist(),'symmetric_ring_NN_avg_mm':float((nd.mean()+bd.mean())*500),'interpretation':'Ring counts differ. Both measured source assemblies overlap in y; no one-to-one exact seam, require dedicated adapter or preserve original overlap and validate poses.'}
 face_ids=np.isin(np.repeat(np.arange(len(g['F'])),[len(f)-2 for f in g['F']]),shell['rawFaceIndices'])
 nv=np.cross(P[S[:,1]]-P[S[:,0]],P[S[:,2]]-P[S[:,0]]);nv/=np.maximum(np.linalg.norm(nv,axis=-1,keepdims=True),1e-30)
 an=g['TN'][face_ids];an/=np.maximum(np.linalg.norm(an,axis=-1,keepdims=True),1e-30);ang=np.degrees(np.arccos(np.clip((nv[:,None,:]*an).sum(-1),-1,1)))
 f=FBX(raw);bone_count=sum(x.name=='Model'and text(x.props[2]) in ('LimbNode','Root') for x in f.tree('Objects').kids)
 nonzero_default_morph_channels=sum(x.name=='Deformer'and text(x.props[2])=='BlendShapeChannel' and abs(float(x.value('DeformPercent',0)))>1e-12 for x in f.tree('Objects').kids)
 rr={'full_bone_count':bone_count,'nonzero_default_morph_channels':nonzero_default_morph_channels,'native_vs_geometric_corner_normal_angle_median_p95_deg':np.percentile(ang,[50,95]).tolist(),'native_FBX_SHA':sha_raw(raw),'T_total':sum(len(x['T'])for x in d.values()),'mesh_objects':len(d),'head_total':{'V':len(P),'T':len(g['T']),'polygons':len(g['F']),'components_raw':len(C),'components_position_weld_0.1um':len(CW),'raw_boundary_edges':sum(c['boundaryEdges']for c in C),'raw_nonmanifold_edges':sum(c['nonman']for c in C),'raw_same_directed_interior':sum(c['sameDir']for c in C),'weld_nonmanifold_edges':sum(c['nonman']for c in CW),'zero_area_triangles':int((triN<=1e-14).sum()),'planar_components':sum(np.ptp(P[c['rawVIndices'],2])<1e-6 for c in C),'planar_component_triangles':sum(c['tri']for c in C if np.ptp(P[c['rawVIndices'],2])<1e-6),'materials':g['mat'],'skin':{'joints_nonempty':len(jn),'unweightedV':int((we<=1e-8).sum()),'maxWeightError':float(abs(we-1).max()),'maxPositiveInfluences':int(num.max()),'main_shell_joint_support':[{k:v for k,v in j.items()if k!='supportV'}for j in jn if j['main_shellV']>0]},'morph_channels':len(g['shapes']),'nonzero_morph_channels':len(active),'main_shell_nonzero_morph_channels':sum(np.any(np.linalg.norm(a[vv],axis=1)>1e-8)for a in active.values())},'main_shell':compact(shell)|{'tri_zero_area':int((shellN<=1e-14).sum()),'weld_V':CW[0]['uniqueV'],'boundary_loops':[cleanRing(q)for q in sr],'dimensions':norm,'polygon_histogram':dict(collections.Counter(len(g['F'][i])for i in shell['rawFaceIndices']))},'ears':[compact(C[i])|{'component':i}for i in ears],'morph_selected':controls,'body_identity':res,'neck_comparison':nr0,'other_head_related_source_meshes':{k:{'T':len(q['T']),'V':len(q['P'])}for k,q in d.items()if k.lower().startswith('hair')or 'ear'in k.lower()or k=='Horn'}}
 r['donors'][name]=rr
 print(name,'head',rr['head_total'],'ear',[c['tri']for c in rr['ears']],'body',res,'neck',nr0,'dimensions',norm,flush=True)
 print(name,'key controls',[(k,v['movedV'],v['shellV'],round(v['max_mm'],3),[(q['component'],q['T'],q['changedV'])for q in v['components'][:5]])for k,v in controls.items()],flush=True)
with zipfile.ZipFile(D/'private'/'akane_ver1.0.zip')as z,z.open('akane ver1.0/VRM/VRM_akane.vrm')as f:
 header=f.read(20);magic,vers,n,jlen,ch=struct.unpack('<4s4I',header);assert magic==b'glTF' and ch==0x4e4f534a
 h=hashlib.sha256(header);buf=f.read(jlen);h.update(buf);j=json.loads(buf)
 for data in iter(lambda:f.read(2**20),b''):h.update(data)
 v=j['extensions']['VRM'];m=j['meshes'][0];r['akane_VRM_1_0']={'sha':h.hexdigest(),'GLB_version':vers,'generator':j['asset']['generator'],'bytes':n,'title':v['meta']['title'],'author':v['meta']['author'],'license':v['meta']['licenseName'],'commercialUse':v['meta']['commercialUssageName'],'mesh_count':len(j['meshes']),'triangles':sum(j['accessors'][p['indices']]['count']//3 for m in j['meshes']for p in m['primitives']),'primitive_sum_morph_targets':sum(len(p.get('targets',[]))for p in m['primitives']),'bone_count_vrm_humanoid':len(v['humanoid']['humanBones']),'expression_groups':len(v['blendShapeMaster']['blendShapeGroups']),'animations':len(j.get('animations',[])),'scope':'Original v1.0 baked VRM metadata only; use PC FBX or Blend as editable authoring records.'}
r['akane_blend_1_0']=json.loads((D/'private'/'donor-akane-blend-receipt.json').read_text())
# only scalar source audit, no P/I, raw vertex IDs or morph delta arrays
(D/'private'/'donor-source-audit.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,default=lambda v:v.item()))
