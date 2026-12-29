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
states=[('rest',None,0),('bend_half','TorsoBend_X',.5),('bend_full','TorsoBend_X',1),('side_half','TorsoSide_Z',.5),('side_full','TorsoSide_Z',1)]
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
def main():
 start=time.monotonic();cfg=json.load(open(D/'observation/packet.json'));ob=dict(np.load(D/'observation/rim-rig.npz'));a=np.load(D/'eval-private/source.npz');sr=json.load(open(D/'eval-private/truth-export.json'));rr=json.load(open(D/'export-receipt.json'));truth=read('truth',a,ob,sr['truth']);ctx=read('context',{'P':a['context_P'],'F':a['context_F']},ob,sr['context']);models={'source':truth,'A':read('A',np.load(D/'A-geometry.npz'),ob,rr['A']),'C':read('C',np.load(D/'C-geometry.npz'),ob,rr['C'])}
 assert all(z['clips']==truth['clips'] for z in [ctx,models['A'],models['C']]);assert np.array_equal(models['A']['F'],models['C']['F'])and np.array_equal(models['A']['W'],models['C']['W'])and np.array_equal(models['A']['raw'][:,:2],models['C']['raw'][:,:2])
 E=D/'evaluation';E.mkdir();out={'scope':'Actual source native anterior patch and exact source outside native context; same source-assisted rim, true newly visible depth training oracle, frozen prior B and common chart/rig/skin. Held oblique depth/physical normals and actual native diagnostic pose, no captured motion, no hidden target fitting.','candidate_freeze_sha':sha(D/'candidate-freeze.sha256'),'native':{},'states':{},'views':{},'anatomy':{}}
 for k,z in models.items():
  u=z['cu'];v=truth['cu'];out['native'][k]={**z['native'],'actual_cuff_P_max_m':float(abs(z['raw'][u]-truth['raw'][v]).max()),'actual_cuff_W_max':float(abs(z['W'][u]-truth['W'][v]).max()),'actual_cuff_pose_max_m':{s:float(abs(z['P'][s][u]-truth['P'][s][v]).max())for s,_,_ in states},'actual_rest_geometric_seam':seam(z['P']['rest'],z['F'],ctx['P']['rest'],ctx['F'],set(u.tolist()))}
 views=cfg['held_views'];span,S=cfg['span_m'],cfg['res'];norm=lambda P,F:render.unit(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]))
 for si,(state,_,_)in enumerate(states):
  rows={};v0={}
  for k,z in models.items():
   P=z['P'][state];F=z['F'];CP=ctx['P'][state];CF=ctx['F'];p=exact(P,F,np.ones(len(F),bool));c=cross_exact(P,F,CP,CF);row={'topology':ds.top(P,F),'self':len(p),'context':len(c)}
   if k!='source':row['surface']=ds.surface(truth['P'][state],truth['F'],P,F,20261229+si)
   np.savez_compressed(E/f'{k}-{state}-physical.npz',P=P,F=F,self_pairs=p,context_pairs=c)
   # Actual full source exterior participates in rendered local patch visibility.
   for i,view in enumerate(views if state=='rest'else [views[0],views[2]]):
    V=np.vstack([P,CP]);G=np.vstack([F,CF+len(P)]);_,cl,wi,ids,dep,face=render.render(V,G,*view,span,S,owner=np.r_[np.ones(len(F),int),np.zeros(len(CF),int)]);mask=ids==1;nm=norm(V,G)
    for mode,img in [('mask',mask.astype('u1')*255),('context-clay',cl),('context-wire',wi),('patch-clay',np.where(mask,cl,245).astype('u1'))]:Image.fromarray(img).save(E/f'{k}-{state}-{i}-{mode}.png')
    if k=='source':v0[i]=(mask,dep,face,nm)
    elif state=='rest':
     ma,depth,fi,fn=v0[i];cm=binary_erosion(ma&mask,iterations=2);assert cm.sum()>2000
     dd=(dep[cm]-depth[cm])*1000;an=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',nm[face[cm]],fn[fi[cm]]),-1,1)))
     row.setdefault('views',{})[str(i)]={**score(ma,mask),'common_visible_pixels':int(cm.sum()),'depth_RMS_mm':float(np.sqrt(np.mean(dd**2))),'actual_screen_geometric_normal_mean_deg':float(an.mean())}
   rows[k]=row
  out['states'][state]=rows;print(state,{k:[v['self'],v['context'],v.get('surface',{}).get('source_to_candidate_RMS_mm')]for k,v in rows.items()},flush=True)
 # True independent source/candidate world front-depth contrast, fixed anatomical windows; navel center from train-only qualified field.
 grid=np.array([(x,y)for y in np.arange(.925,.9521,.004)for x in np.arange(-.055,.0551,.004)])
 side=abs(grid[:,0])>=.025;mid=abs(grid[:,0])<=.012
 layout=json.load(open(D/'field-layout-private.json'));nv=next((q for q in layout if q['name']=='navel'),None)
 for k,z in models.items():
  world=z['P']['rest']+ob['origin'];h=ray(grid,world,z['F']);assert np.isfinite(h[side|mid]).mean()>=.80
  out['anatomy'][k]={'chest_bilateral_minus_midline_depth_mm':float((np.nanmean(h[side])-np.nanmean(h[mid]))*1000),'chest_valid_fraction':float(np.isfinite(h).mean())}
  if nv is not None:
   c=np.asarray(nv['center']);q=np.array([(x,y)for y in np.arange(c[1]-.014,c[1]+.0141,.002)for x in np.arange(c[0]-.014,c[0]+.0141,.002)]);rad=np.linalg.norm(q-c,axis=1);h=ray(q,world,z['F'])
   out['anatomy'][k]['navel_ring_minus_center_depth_mm']=float((np.nanmean(h[(rad>=.008)&(rad<=.014)])-np.nanmean(h[rad<=.004]))*1000)
 agg={}
 for k in ['A','C']:
  rows=[q[k]for q in out['states'].values()];rest=rows[0];v=list(rest['views'].values());n=out['native'][k];io=[x['IoU']for x in v];d=np.mean([x['depth_RMS_mm']for x in v]);nor=np.mean([x['actual_screen_geometric_normal_mean_deg']for x in v])
  g={'same_valid_disk':all(q['topology']['T']==498 and q['topology']['boundary']==116 and q['topology']['Euler']==1 and not any(q['topology'][j]for j in ['nonmanifold','bad_winding','degenerate'])for q in rows),'rest_RMS':rest['surface']['source_to_candidate_RMS_mm']<=5,'rest_geometric_normal':rest['surface']['mean_normal_deg']<=25,'held_mean_depth_RMS':float(d)<=5,'mean_held_IoU':float(np.mean(io))>=.92,'each_held_IoU':min(io)>=.85,'all_flex_RMS':all(q['surface']['source_to_candidate_RMS_mm']<=8 for q in rows[1:]),'native_cuff_exact':n['actual_cuff_P_max_m']==0 and n['actual_cuff_W_max']<2e-7 and max(n['actual_cuff_pose_max_m'].values())<1e-7,'source_relative_contacts':all(q[k]['self']<=q['source']['self']and q[k]['context']<=q['source']['context']for q in out['states'].values())}
  agg[k]={'criteria':g,'count':sum(g.values()),'total':len(g),'all_pass':all(g.values()),'rest_RMS_mm':rest['surface']['source_to_candidate_RMS_mm'],'rest_surface_normal_deg':rest['surface']['mean_normal_deg'],'held_mean_depth_RMS_mm':float(d),'held_mean_screen_normal_deg':float(nor),'held_mean_IoU':float(np.mean(io)),'min_held_IoU':min(io),'mean_flex_RMS_mm':float(np.mean([q['surface']['source_to_candidate_RMS_mm']for q in rows[1:]]))}
 A,C=agg['A'],agg['C'];c0=out['anatomy']['source']['chest_bilateral_minus_midline_depth_mm'];x=abs(out['anatomy']['A']['chest_bilateral_minus_midline_depth_mm']-c0);y=abs(out['anatomy']['C']['chest_bilateral_minus_midline_depth_mm']-c0)
 g={'rest_RMS_gain20pct':C['rest_RMS_mm']<=.8*A['rest_RMS_mm'],'visible_depth_gain20pct':C['held_mean_depth_RMS_mm']<=.8*A['held_mean_depth_RMS_mm'],'no_held_normal_regression':C['held_mean_screen_normal_deg']<=A['held_mean_screen_normal_deg'],'no_flex_RMS_regression_over1mm':C['mean_flex_RMS_mm']<=A['mean_flex_RMS_mm']+1,'chest_contrast_error_gain30pct':y<=.7*x,'no_new_context_vs_A':all(q['C']['self']<=q['A']['self']and q['C']['context']<=q['A']['context']for q in out['states'].values()),'C_absolute_all_pass':C['all_pass']}
 out['aggregate']=agg;out['comparison']={'criteria':g,'count':sum(g.values()),'total':len(g),'all_pass':all(g.values()),'rest_relative_RMS_gain':1-C['rest_RMS_mm']/A['rest_RMS_mm'],'held_depth_relative_RMS_gain':1-C['held_mean_depth_RMS_mm']/A['held_mean_depth_RMS_mm'],'chest_contrast_abs_error_A_mm':x,'chest_contrast_abs_error_C_mm':y};out['seconds']=time.monotonic()-start;save(E/'result.json',out);print(agg,out['comparison'],out['anatomy'],flush=True)
if __name__=='__main__':main()
