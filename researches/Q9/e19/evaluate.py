"""Independent true actual patch/visible held depth and normal with true unchanged context."""
import sys,json,time,hashlib,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion,distance_transform_edt
import render
D=Path(__file__).resolve().parent;R=Path(sys.argv[1]);E14=Path(sys.argv[2]);sys.path.insert(0,str(R/'base/qa'));sys.path.insert(0,str(E14))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
sp=importlib.util.spec_from_file_location('ds',E14/'evaluate-recover.py');ds=importlib.util.module_from_spec(sp);sp.loader.exec_module(ds)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
states=[('rest',None,0),('lower_half','ShoulderLower_X',.5),('lower_full','ShoulderLower_X',1),('swing_half','ShoulderSwing_Z',.5),('swing_full','ShoulderSwing_Z',1)]
def read(k,a,ob,e):
 g=PosedGLB(D/(k+'.glb'));p=g.doc['meshes'][0]['primitives'][0];A=p['attributes'];P=g.array(A['POSITION']);F=g.array(p['indices']).reshape(-1,3).astype(int);J=g.array(A['JOINTS_0']).astype(int);W=np.zeros((len(P),60));we=g.array(A['WEIGHTS_0'])
 for j in range(4):np.add.at(W,(np.arange(len(P)),J[:,j]),we[:,j])
 assert np.array_equal(P,(a['P']+ob['origin']).astype('f4')) and np.array_equal(F,a['F']);assert np.array_equal(g.array(g.doc['skins'][0]['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1),np.linalg.inv(ob['bind']).astype('f4'))
 assert np.isfinite(g.array(A['NORMAL'])).all();poses={};clips={}
 for state,clip,t in states:
  p=g.parts()[0]if clip is None else g.parts(clip=clip,time=t)[0];assert np.array_equal(p.triangles,F);poses[state]=p.points-ob['origin']
 for q in g.doc['animations']:clips[q['name']]=[[h['target'],g.array(q['samplers'][h['sampler']]['input']).tolist(),g.array(q['samplers'][h['sampler']]['output']).tolist()]for h in q['channels']]
 return {'P':poses,'F':F,'W':W,'raw':P,'cu':np.asarray(e['cuff'],int)[np.argsort(e['obs_cuff_ids'])],'clips':clips,'native':{'V':len(P),'T':len(F),'actual_bind_exact':True,'actual_P_I_exact':True,'finite_normal':True,'weight_row_error':float(np.max(abs(W.sum(1)-1))),'clips':list(clips)}}
def score(a,b):
 e=a&~binary_erosion(a);f=b&~binary_erosion(b)
 return {'IoU':float((a&b).sum()/(a|b).sum()),'symmetric_contour_px':float((distance_transform_edt(~e)[f].mean()+distance_transform_edt(~f)[e].mean())/2)}
def ray(Q,P,F):
 t=P[F];a=t[:,0,:2];e=t[:,1,:2]-a;f=t[:,2,:2]-a;d=e[:,0]*f[:,1]-e[:,1]*f[:,0];ix=np.flatnonzero(d>1e-11);a=a[ix];e=e[ix];f=f[ix];d=d[ix];z=[]
 for q in Q:
  w=q-a;b=(w[:,0]*f[:,1]-w[:,1]*f[:,0])/d;c=(e[:,0]*w[:,1]-e[:,1]*w[:,0])/d;good=(b>=-1e-8)&(c>=-1e-8)&(b+c<=1+1e-8);k=np.flatnonzero(good)
  z.append(float(np.max((1-b[k]-c[k])*t[ix[k],0,2]+b[k]*t[ix[k],1,2]+c[k]*t[ix[k],2,2]))if len(k)else np.nan)
 return np.array(z)
def seam(P,F,CP,CF,cu):
 nn=render.unit(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]));cn=render.unit(np.cross(CP[CF[:,1]]-CP[CF[:,0]],CP[CF[:,2]]-CP[CF[:,0]]))
 def key(a,b):return tuple(sorted((tuple(np.rint(a/1e-7).astype('i8')),tuple(np.rint(b/1e-7).astype('i8')))))
 p={};c={}
 for i,f in enumerate(F):
  for u,v in zip(f,np.roll(f,-1)):
   if u in cu and v in cu:p.setdefault(key(P[u],P[v]),[]).append(i)
 for i,f in enumerate(CF):
  for u,v in zip(f,np.roll(f,-1)):
   q=key(CP[u],CP[v])
   if q in p:c.setdefault(q,[]).append(i)
 ar=[]
 for k in p:
  if len(p[k])==1 and len(c.get(k,[]))==1:ar.append(float(np.degrees(np.arccos(np.clip(nn[p[k][0]]@cn[c[k][0]],-1,1)))))
 return {'matching_rim_edges_measured':len(ar),'mean_geometric_join_dihedral_deg':float(np.mean(ar))if ar else None,'p95_geometric_join_dihedral_deg':float(np.quantile(ar,.95))if ar else None,'max_geometric_join_dihedral_deg':float(max(ar))if ar else None}

def seam_detail(P,F,CP,CF,cu,qual):
 nn=render.unit(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]));cn=render.unit(np.cross(CP[CF[:,1]]-CP[CF[:,0]],CP[CF[:,2]]-CP[CF[:,0]]))
 def key(a,b):return tuple(sorted((tuple(np.rint(a/1e-7).astype('i8')),tuple(np.rint(b/1e-7).astype('i8')))))
 ep={};ec={};rim=[key(P[u],P[v])for u,v in zip(cu,np.roll(cu,-1))]
 for i,f in enumerate(F):
  for u,v in zip(f,np.roll(f,-1)):
   if u in cu and v in cu:ep.setdefault(key(P[u],P[v]),[]).append(i)
 for i,f in enumerate(CF):
  for u,v in zip(f,np.roll(f,-1)):
   k=key(CP[u],CP[v])
   if k in ep:ec.setdefault(k,[]).append(i)
 ang=[];ff=[]
 for k in rim:
  assert len(ep[k])==1 and len(ec[k])==1
  i,j=ep[k][0],ec[k][0];ang.append(float(np.degrees(np.arccos(np.clip(nn[i]@cn[j],-1,1)))));ff.append(i)
 ang=np.array(ang);outer=np.array(ff,int);edges={}
 for fi,f in enumerate(F):
  for u,v in zip(f,np.roll(f,-1)):edges.setdefault(tuple(sorted((u,v))),[]).append(fi)
 first_band=[]
 for E in edges.values():
  if len(E)==2 and ((E[0] in outer)!=(E[1] in outer)):
   first_band.append(float(np.degrees(np.arccos(np.clip(nn[E[0]]@nn[E[1]],-1,1)))))
 return {'matching_rim_edges':len(ang),'mean_deg':float(ang.mean()),'p95_deg':float(np.quantile(ang,.95)),'max_deg':float(ang.max()),'qualified_observed_p95_deg':float(np.quantile(ang[qual],.95)),'unqualified_p95_deg':float(np.quantile(ang[~qual],.95)),'first_exit_band_edges':len(first_band),'first_exit_band_p95_deg':float(np.quantile(first_band,.95)),'first_exit_band_max_deg':float(max(first_band)),'angles_deg':ang.tolist()}
def main():
 start=time.monotonic();cfg=json.load(open(D/'observation/packet.json'));ob=dict(np.load(D/'observation/rim-rig.npz'));a=np.load(D/'eval-private/source.npz');sr=json.load(open(D/'eval-private/truth-export.json'));rr=json.load(open(D/'export-receipt.json'));truth=read('truth',a,ob,sr['truth']);ctx=read('context',{'P':a['context_P'],'F':a['context_F']},ob,sr['context']);models={'source':truth,'A':read('A',np.load(D/'A-geometry.npz'),ob,rr['A']),'C':read('C',np.load(D/'C-geometry.npz'),ob,rr['C'])}
 assert all(z['clips']==truth['clips'] for z in [ctx,models['A'],models['C']]);assert np.array_equal(models['A']['F'],models['C']['F']) and np.array_equal(models['A']['W'],models['C']['W'])
 assert np.array_equal(np.load(D/'A-geometry.npz')['chart_X'],np.load(D/'C-geometry.npz')['chart_X'])
 E=D/'evaluation';E.mkdir();out={'scope':'Actual CC0 native source shoulder disk plus exact exterior source context; same known native rim and rig, actual source-visible depth oracle both arms; C only additionally observes exterior tangent planes, no hidden source interior fitting. Native diagnostic shoulder rotation, not captured motion.','candidate_freeze_sha':sha(D/'candidate-freeze.sha256'),'native':{},'states':{}}
 qual=np.load(D/'observation/exterior-tangent.npz')['qualified']
 for k,z in models.items():
  u=z['cu'];v=truth['cu'];out['native'][k]={**z['native'],'actual_cuff_P_max_m':float(abs(z['raw'][u]-truth['raw'][v]).max()),'actual_cuff_W_max':float(abs(z['W'][u]-truth['W'][v]).max()),'actual_cuff_pose_max_m':{s:float(abs(z['P'][s][u]-truth['P'][s][v]).max())for s,_,_ in states},'rest_geometric_seam':seam_detail(z['P']['rest'],z['F'],ctx['P']['rest'],ctx['F'],u,qual)}
 views=cfg['held_views'];span,S=cfg['span_m'],cfg['res'];norm=lambda P,F:render.unit(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]))
 for si,(state,_,_) in enumerate(states):
  rows={};v0={};pairs={}
  for k,z in models.items():
   P=z['P'][state];F=z['F'];CP=ctx['P'][state];CF=ctx['F'];p=exact(P,F,np.ones(len(F),bool));c=cross_exact(P,F,CP,CF);c=np.asarray(c).reshape(-1,2);p=np.asarray(p).reshape(-1,2)
   cids=set(c[:,1].tolist());pairs[k]=cids;row={'topology':ds.top(P,F),'self':len(p),'context':len(c),'distinct_exterior_context_faces':len(cids),'new_exterior_context_faces_vs_source':len(cids-pairs['source'])}
   if k!='source':row['surface']=ds.surface(truth['P'][state],truth['F'],P,F,20261229+si)
   if k=='C':row['new_exterior_context_faces_vs_A']=len(cids-pairs['A'])
   np.savez_compressed(E/f'{k}-{state}-physical.npz',P=P,F=F,self_pairs=p,context_pairs=c)
   for i,view in enumerate(views if state=='rest'else [views[1],views[3]]):
    V=np.vstack([P,CP]);G=np.vstack([F,CF+len(P)]);_,cl,wi,ids,dep,face=render.render(V,G,*view,span,S,owner=np.r_[np.ones(len(F),int),np.zeros(len(CF),int)]);mask=ids==1;nm=norm(V,G)
    for mode,img in [('mask',mask.astype('u1')*255),('context-clay',cl),('context-wire',wi),('patch-clay',np.where(mask,cl,245).astype('u1'))]:Image.fromarray(img).save(E/f'{k}-{state}-{i}-{mode}.png')
    if k=='source':v0[i]=(mask,dep,face,nm)
    elif state=='rest':
     ma,depth,fi,fn=v0[i];cm=binary_erosion(ma&mask,iterations=2)
     q={**score(ma,mask),'common_visible_pixels':int(cm.sum())}
     if cm.sum()>2000:
      dd=(dep[cm]-depth[cm])*1000;an=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',nm[face[cm]],fn[fi[cm]]),-1,1)));q.update({'depth_RMS_mm':float(np.sqrt(np.mean(dd**2))),'screen_geometric_normal_mean_deg':float(an.mean())})
     else:q.update({'depth_RMS_mm':None,'screen_geometric_normal_mean_deg':None})
     row.setdefault('views',{})[str(i)]=q
   rows[k]=row
  out['states'][state]=rows;print(state,{k:[v['self'],v['context'],v['new_exterior_context_faces_vs_source']]for k,v in rows.items()},flush=True)
 ag={}
 for k in ['A','C']:
  rows=[r[k]for r in out['states'].values()];rest=rows[0];v=list(rest['views'].values());n=out['native'][k];io=[x['IoU']for x in v];ok=all(x['depth_RMS_mm']is not None for x in v);d=float(np.mean([x['depth_RMS_mm']for x in v]))if ok else None;nor=float(np.mean([x['screen_geometric_normal_mean_deg']for x in v]))if ok else None
  s=n['rest_geometric_seam'];src=out['native']['source']['rest_geometric_seam']
  g={'valid_same_disk_all_poses':all(q['topology']['T']==191 and q['topology']['V']==125 and q['topology']['boundary']==57 and q['topology']['Euler']==1 and not any(q['topology'][i]for i in ['nonmanifold','bad_winding','degenerate'])for q in rows),'native_cuff_exact':n['actual_cuff_P_max_m']==0 and n['actual_cuff_W_max']<=2e-7 and max(n['actual_cuff_pose_max_m'].values())<=1e-7,'rest_RMS':rest['surface']['source_to_candidate_RMS_mm']<=3,'rest_geometric_normal':rest['surface']['mean_normal_deg']<=25,'held_depth':ok and d<=4,'held_mean_IoU':float(np.mean(io))>=.90,'all_held_IoU':min(io)>=.85,'all_flex_RMS':all(q['surface']['source_to_candidate_RMS_mm']<=5 for q in rows[1:]),'rest_seam':s['matching_rim_edges']==57 and s['p95_deg']<=max(25.,src['p95_deg']+10),'source_relative_contacts':all(q[k]['self']<=q['source']['self'] and q[k]['context']<=q['source']['context'] and q[k]['new_exterior_context_faces_vs_source']==0 for q in out['states'].values())}
  ag[k]={'criteria':g,'count':sum(g.values()),'total':len(g),'all_pass':all(g.values()),'rest_RMS_mm':rest['surface']['source_to_candidate_RMS_mm'],'rest_geometric_normal_deg':rest['surface']['mean_normal_deg'],'held_mean_depth_RMS_mm':d,'held_mean_screen_normal_deg':nor,'held_mean_IoU':float(np.mean(io)),'held_min_IoU':min(io),'mean_flex_RMS_mm':float(np.mean([q['surface']['source_to_candidate_RMS_mm']for q in rows[1:]])),'rest_seam_p95_deg':s['p95_deg']}
 A,C=ag['A'],ag['C'];g={'seam_p95_gain20pct':C['rest_seam_p95_deg']<=.8*A['rest_seam_p95_deg'],'rest_RMS_noninferiority':C['rest_RMS_mm']<=A['rest_RMS_mm']+.5,'held_depth_noninferiority':C['held_mean_depth_RMS_mm']is not None and A['held_mean_depth_RMS_mm']is not None and C['held_mean_depth_RMS_mm']<=A['held_mean_depth_RMS_mm']+.5,'mean_flex_RMS_noninferiority':C['mean_flex_RMS_mm']<=A['mean_flex_RMS_mm']+1,'A_relative_contacts':all(q['C']['self']<=q['A']['self'] and q['C']['context']<=q['A']['context'] and q['C']['new_exterior_context_faces_vs_A']==0 for q in out['states'].values()),'C_absolute_all_pass':C['all_pass']}
 out['aggregate']=ag;out['comparison']={'criteria':g,'count':sum(g.values()),'total':len(g),'all_pass':all(g.values()),'seam_p95_relative_gain':1-C['rest_seam_p95_deg']/A['rest_seam_p95_deg']};out['seconds']=time.monotonic()-start;save(E/'result.json',out);print(ag,out['comparison'],flush=True)
if __name__=='__main__':main()
