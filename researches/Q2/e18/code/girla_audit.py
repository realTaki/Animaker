"""Private CC0 GirlA source-only native GLB/VRM component audit; no mesh export or fit."""
from donor_probe import *
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,os.environ['ANIMAKE_QA_DIR'])
from posed_glb import PosedGLB
from render_views import Camera,raster,clay,visible_edges
p=D/'private/GirlA_kemomimi.vrm';assert p.stat().st_size==2619432 and sha(p)=='3e8227dc015855987713dda4cac03ef842a403b700d86ac8c3cedd13738a24f2'
m=PosedGLB(p);j=m.doc;parts=m.parts();v=j['extensions']['VRM'];meta=v['meta']
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';title=ImageFont.truetype(font,24);lab=ImageFont.truetype(font,15);sub=ImageFont.truetype(font,18)
def turn(P):return P*np.array([-1,1,-1])
def join(ps):
 return np.vstack([x[0]for x in ps]),np.concatenate([x[1]+s for x,s in zip(ps,np.cumsum([0]+[len(x[0])for x in ps])[:-1])])
def trim(P,T):
 I=np.unique(T);ix=np.full(len(P),-1);ix[I]=np.arange(len(I));return P[I],ix[T],I
def select(P,T,c):
 U,TT,_=trim(P,T[c['rawFaceIndices']]);return U,TT
def draw(P,T,cam,wire=True,bd=None):
 xyz=cam(P);hit,bar,dep=raster(xyz,T,cam.size,one_sided=False);a=clay(P,T,hit,cam)
 if wire:a[visible_edges(xyz,T,dep,cam.span*.0009)]=[64,85,104]
 im=Image.fromarray(a)
 if bd:
  dr=ImageDraw.Draw(im)
  for u,w in bd:dr.line([tuple(xyz[u,:2]),tuple(xyz[w,:2])],fill='#ce4933',width=2)
 return im
def c_comp(c):
 return {k:c[k]for k in ('tri','uniqueV','rawV','boundaryEdges','nonman','sameDir')}|{'boundaryCycles':[{'vertices':n,'closed_cycle':closed}for n,closed,cen,extent in c['loops']]}
def group(node):
 ps=[x for x in parts if x.name.startswith(node+'/')];P=ps[0].points.copy();assert all(np.array_equal(P,x.points)for x in ps)
 T=np.concatenate([x.triangles for x in ps]);P,T,ids=trim(P,T);P=turn(P);C=components(P,T,True)
 n,k,label,pr=next(q for q in m.surfaces()if q[2].startswith(node+'/'));skin=j['skins'][m.nodes[n]['skin']];a=pr['attributes'];J=m.array(a['JOINTS_0']).astype(int)[ids];W=m.array(a['WEIGHTS_0'])[ids]
 rec={'referencedV':len(P),'T':len(T),'rawComponentCount':len(components(P,T)),'positionWeldComponents0_1um':len(C),'source_raw_weight_max_abs_sum_error':float(abs(W.sum(1)-1).max()),'maxPositiveInfluences':int((W>1e-8).sum(1).max()),'components':[]}
 for c in C:
  s=c['rawVIndices'];rec['components'].append(c_comp(c)|{'joint_support':[{'name':j['nodes'][skin['joints'][z]]['name'],'positive_referenced_V':int(np.any((J[s]==z)&(W[s]>1e-8),1).sum())}for z in np.unique(J[s][W[s]>1e-8])],'extent_ratio_source_body_height':(np.ptp(P[s],axis=0)/1.195).tolist(),'centroid_height_ratio_source_body_height':float(P[s,1].mean()/1.195)})
 return P,T,C,rec
fp,ft,fc,fr=group('face');kp,kt,kc,kr=group('kemomimi');op,ot,oc,orr=group('other')
# Main skin shell includes neck and chest collar and rear open skull.
q,t=select(fp,ft,fc[0])
# True welded topology edges for highlighting; never mutate actual source.
from scipy.spatial import cKDTree
W=union_map(len(q),cKDTree(q).query_pairs(1e-7,output_type='ndarray'))
E=collections.Counter(tuple(sorted((int(a),int(b))))for f in W[t]for a,b in zip(f,np.roll(f,-1)))
bd=[e for e,n in E.items()if n==1]
# kemomimi actual 392 shell x2, 741 fur lining x2, 320 tail, 34 top ornament.
ear_parts=[i for i,c in enumerate(kc)if c['tri']in(392,741)]
assert len(ear_parts)==4
earP,earT=join([select(kp,kt,kc[i])for i in ear_parts]);one_ear=[i for i in ear_parts if kc[i]['mid'][0]>.01];ep,et=join([select(kp,kt,kc[i])for i in one_ear]);sp,st=select(kp,kt,next(c for c in kc if c['tri']==392 and c['mid'][0]>.01))
tailp,tailt=select(kp,kt,next(c for c in kc if c['tri']==320))
# Real native tail/cat-ear turns, single-joint rigid weights. Numerically verify a +25 deg rotation (not simulation).
parts0={x.name:x for x in parts}
def rot_test(joint):
 R=Rotation.from_euler('y',25,degrees=True).as_matrix();moved={x.name:x for x in m.parts(turn={joint:R})};ids_by_part={}
 for node,cc,tris,p0 in [('kemomimi',kc,kt,kp)]:
  ps=[parts0[x.name]for x in parts if x.name.startswith(node+'/')];qq=np.concatenate([x.triangles for x in ps]);_,_,ids=trim(ps[0].points,qq);z=turn(moved[ps[0].name].points[ids])
  for i,c in enumerate(cc):
   s=c['rawVIndices'];dv=np.linalg.norm(z[s]-p0[s],axis=1)
   a=tris[c['rawFaceIndices']];ar=np.concatenate([a[:,[0,1]],a[:,[1,2]],a[:,[2,0]]]);d0=np.linalg.norm(p0[ar[:,0]]-p0[ar[:,1]],axis=1);d1=np.linalg.norm(z[ar[:,0]]-z[ar[:,1]],axis=1)
   ids_by_part[str(i)]={'T':c['tri'],'max_position_delta_m':float(dv.max()),'max_edge_length_delta_m':float(abs(d0-d1).max())}
 return ids_by_part
r={'source_sha':sha(p),'bytes':p.stat().st_size,'creator_source':'https://hub.vroid.com/en/characters/5271108759876567944/models/6364672505953706157','license':'Creator catalog explicit CC0 1.0, embedded VRoid permission URL grants commercial/modify/redistribution; VRM licenseName Other not literally CC0. Source audit only, no external upload.','embedded_license_meta':{k:meta.get(k)for k in ('title','author','licenseName','commercialUssageName','otherLicenseUrl')},'generator':j['asset']['generator'],'VRM_spec':v.get('specVersion'),'T_total':sum(len(x.triangles)for x in parts),'native_meshes':len(j['meshes']),'skin_count':len(j['skins']),'humanoid_joint_count':len(v['humanoid']['humanBones']),'native_unique_skin_bones':len({k for s in j['skins']for k in s['joints']}),'animations':len(j.get('animations',[])),'native_morph_targets':sum(len(a.get('targets',[]))for m0 in j['meshes']for a in m0['primitives']),'VRM_expression_groups':len(v['blendShapeMaster']['blendShapeGroups']),'actual_bound_expression_groups':sum(bool(g.get('binds')or g.get('materialValues'))for g in v['blendShapeMaster']['blendShapeGroups']),'spring_bone_group_count':len(v['secondaryAnimation']['boneGroups']),'spring_bone_active_chain_count':sum(bool(g['bones'])for g in v['secondaryAnimation']['boneGroups']),'spring_bone_collider_count':len(v['secondaryAnimation']['colliderGroups']),'groups':{'face':fr,'kemomimi':kr,'other':orr},'kemomimi_head_yaw25deg':rot_test('Head'),'kemomimi_hips_yaw25deg':rot_test('Hips'),'scope':'Source fixed camera CPU triangle clay and wire, after exact glTF skin rest positions; no original textures/shader evaluated; no deformation design, physics simulation or character fit.'}
# Exact topology of the closed tail from actual welded triangle graph.
tu=union_map(len(tailp),cKDTree(tailp).query_pairs(1e-7,output_type='ndarray'));tt=tu[tailt];te={tuple(sorted((int(a),int(b))))for f in tt for a,b in zip(f,np.roll(f,-1))}
adj=collections.defaultdict(set)
for a,b in te:adj[a].add(b);adj[b].add(a)
poles=[k for k,v0 in adj.items()if len(v0)==10]
assert len(poles)==2
pole=max(poles,key=lambda k:tailp[k,1]);seen={pole};layers=[[pole]]
while True:
 front=set().union(*(adj[k]for k in layers[-1]))-seen
 if not front:break
 seen|=front;layers.append(sorted(front))
lc=[len(q)for q in layers]
assert lc==[1]+[10]*16+[1]
cent=np.array([tailp[q].mean(0)for q in layers]);dd=np.linalg.norm(np.diff(cent,axis=0),axis=1);rad=[np.linalg.norm(tailp[q]-cent[k],axis=1).mean()for k,q in enumerate(layers)if len(q)>1]
r['tail_topology']={'welded_vertices':len(adj),'edges':len(te),'triangles':len(tt),'Euler':len(adj)-len(te)+len(tt),'BFS_layers_from_proximal_pole':lc,'interior_ring_count':16,'vertices_per_ring':10,'mean_radius_min_m':float(min(rad)),'mean_radius_max_m':float(max(rad)),'centerline_polyline_length_m':float(dd.sum()),'source_head_turn_rigid':True,'scope':'Measured graph, centerline and radius scalars only; no raw ring coordinates or rebuild.'}
# Board with actual source baseline and disassembly; ordinary front and side disclose missing scalp.
wholeP,wholeT=join([(fp,ft),(kp,kt),(op,ot)])
target=[0,1.035,.018];span=.35
im=Image.new('RGB',(1460,910),'#f5f3ee');dr=ImageDraw.Draw(im)
dr.text((12,7),'GirlA kemomimi · original CC0 VRM geometry',font=title,fill='#253d52')
dr.text((12,39),'Actual 14,423 triangles. CPU clay / wire of native geometry; front = original −Z. No texture shader, no fit.',font=lab,fill='#38586f')
tiles=[('Complete frontal',wholeP,wholeT,0,[0,.60,.05],1.34,False,None),('Complete profile + tail',wholeP,wholeT,90,[0,.60,.08],1.34,True,None),('Face only front',fp,ft,0,target,.32,False,None),('Skin profile wire',q,t,90,target,.32,True,None),('Rear boundary',q,t,145,target,.32,True,bd)]
for i,(L,P0,T0,yaw,target0,span0,w,b)in enumerate(tiles):
 x=10+i*289;dr.text((x,72),L,font=sub,fill='#2a465e');im.paste(draw(P0,T0,Camera(target0,span0,yaw,0,(366,278)),w,b),(x,100))
tiles=[('Ear pair + fur (2,266T)',earP,earT,0,[0,1.12,-.05],.49,True,None),('One ear, rear / 145°',ep,et,145,(ep.min(0)+ep.max(0))/2,.23,True,None),('One outer shell (392T)',sp,st,40,(sp.min(0)+sp.max(0))/2,.23,True,None),('Tail only (320T)',tailp,tailt,90,(tailp.min(0)+tailp.max(0))/2,.44,True,None),('Face front topology',q,t,0,target,.32,True,None)]
for i,(L,P0,T0,yaw,target0,span0,w,b)in enumerate(tiles):
 x=10+i*289;dr.text((x,494),L,font=sub,fill='#2a465e');im.paste(draw(P0,T0,Camera(target0,span0,yaw,0,(365,278)),w,b),(x,522))
dr.text((12,887),'Cat ears and tail are separable geometry but only Head/Hips weighted; no specialized motion chain or native expressive morphs.',font=lab,fill='#36566a')
im.save(D/'private'/'girla-actual-topology.jpg',quality=92,optimize=True)
r['board_sha256']=sha(D/'private'/'girla-actual-topology.jpg')
(D/'private'/'girla-source-audit.json').write_text(json.dumps(r,indent=2,ensure_ascii=False,default=lambda x:x.item()))
print('T',r['T_total'],'face',fr['T'],'kemomimi',kr['T'],'other',orr['T'],'bone',r['native_unique_skin_bones'],'all actual morphs',r['native_morph_targets'])
print('head turn',r['kemomimi_head_yaw25deg'])
print('board',r['board_sha256'])
