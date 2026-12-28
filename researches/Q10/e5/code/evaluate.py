"""Fixed actual stock GPU image metrics, no source fitting/parameter change."""
from common import *
from scipy.ndimage import binary_dilation,binary_erosion,distance_transform_edt,label as conn
import argparse,time
E=np.ones((3,3),bool)
def fr(x):return float(np.mean(x)) if len(x) else None
def luma(x):return x@np.asarray([.299,.587,.114])
def sc_rgb(p):
 x=np.asarray(Image.open(p).convert('RGB').resize((W,H)),int);r,g,b=x.transpose(2,0,1);l=(r>=238)&(g>=215)&(b>=190)&(r-b>=12)&(r-g>=7);s=(r>=205)&(r<=237)&(g>=170)&(g<=207)&(b>=150)&(b<=190)&(r-g>=22)&(g-b>=12);return x,l,s
def source_metric(source_dir,frame,skin,shade_m):
 x,l,s=sc_rgb(source_dir/f'source-bare-{frame}.jpg');m=np.asarray(Image.open(source_dir/f'base-source-mask-f{frame}.png').convert('L'))>128;yy,xx=np.mgrid[:H,:W]
 valid=binary_erosion(m,iterations=2)&binary_erosion(skin,structure=E,iterations=1)&(yy>=45)&(yy<321)&(l|s)&(yy%2==0)&(xx%2==0)
 q=s[valid];v=shade_m[valid];a=int(q.sum());b=int((~q).sum());assert a and b
 return dict(samples=len(q),sourceShade=a,sourceLit=b,balancedAccuracy=float(.5*(v[q].mean()+(~v[~q]).mean())),shadeIoU=float((v&q).sum()/max(1,(v|q).sum())),accuracy=float((v==q).mean()))
def component_count(mask):
 z,n=conn(mask,structure=E);c=np.bincount(z.ravel(),minlength=n+1)[1:];return {'n':int(n),'smallUnder16':int((c<16).sum()),'largest':int(c.max())if len(c)else 0}
def measure(rgb,owner0,region,shade0,skin):
 assert np.array_equal(skin,owner0==1),'Actual skin shade pass support differs from true owner ID'
 near=binary_erosion(skin,structure=E,iterations=1)&binary_dilation(np.isin(owner0,[2,3,4,5]),structure=E,iterations=3)
 edge=binary_erosion(skin,structure=E,iterations=1)&((shade0&binary_dilation(skin&~shade0,structure=E))|((skin&~shade0)&binary_dilation(shade0,structure=E)))
 n=int(near.sum());contact=int((near&edge).sum())
 dist,ix=distance_transform_edt(~skin,return_indices=True);feature=(owner0==4)|(owner0==5);use=feature&(dist<=3);y=luma(rgb.astype(float));diff=y[ix[0][use],ix[1][use]]-y[use]
 right,left,nr,nl=region;face=(right|left);assert (face&~skin).sum()==0
 return dict(nearFeaturePixels=n,nearShadowEdgeContactPixels=contact,edgeContactRate=contact/n if n else None,darkFeatureContrastSamples=int(len(diff)),darkFeatureContrastP10=float(np.quantile(diff,.1))if len(diff)else None,darkFeatureContrastMedian=float(np.median(diff))if len(diff)else None,trueSkinPixels=int(skin.sum()),trueFacePixels=int(face.sum()),trueFaceShadeFraction=fr(shade0[face]),rightShadeFraction=fr(shade0[right]),leftShadeFraction=fr(shade0[left]),noseRightPixels=int(nr.sum()),noseLeftPixels=int(nl.sum()),noseRightShadeFraction=fr(shade0[nr]),noseLeftShadeFraction=fr(shade0[nl]),shadeFaceComponents=component_count(face&shade0),litFaceComponents=component_count(face&~shade0))
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--source-crops',type=Path,required=True);args=p.parse_args();O=D/'evaluation';assert not (O/'result.json').exists()
 f=json.loads((D/'frozen.json').read_text());assert all(sha(D/k)==v for k,v in f['files'].items());assert all(sha(args.source_crops/k)==v for k,v in P['sourceHashes'].items())
 data=json.loads((O/'stock-pixels-private.json').read_text());j,b,h=glb(args.source);assert data['geometry']==data['reloadGeometry'];rows0=[]
 for x in data['geometry']:
  n=x['node'];m=j['meshes'][j['nodes'][n]['mesh']]['primitives'][0];y={k:hashlib.sha256(arr(j,b,i).tobytes()).hexdigest()for k,i in [('P',m['attributes']['POSITION']),('N',m['attributes']['NORMAL']),('I',m['indices'])]};rows0.append(dict(node=n,vertices=x['vertices'],triangles=x['triangles'],actualRawAttributeExact=bool(all(x[k]==v for k,v in y.items())),hashes=y))
 stock=[];forwards=data['stockRows']
 for x in forwards:
  a,b,c=[decode(x[k])for k in ('before','restored','fresh')];stock.append(dict(frame=x['frame'],sameRestoredPixels=bool(np.array_equal(a,b)),sameFreshPixels=bool(np.array_equal(a,c)),maxRestoreChannelDiff=int(abs(a.astype(int)-b).max()),maxFreshChannelDiff=int(abs(a.astype(int)-c).max())))
 assert len(stock)==3
 os={k:owner(decode(v))for k,v in data['ownerID'].items()};rr={k:regions(decode(v))for k,v in data['regions'].items()};rows=[];cases={x['id']:x for x in data['cases']}
 for x in data['cases']:
  k=x['idKey'];o=os[k];r=rr[k];rec={v:x[v] for v in ('id','view','light','pose','idKey')};rec['arms']={}
  for a in 'AB':
   rgb=decode(x[a]['color']);s,skin=shade(decode(x[a]['shade']));v=measure(rgb,o,r,s,skin)
   if x['id'].startswith('source'):v['historicalDesign']=source_metric(args.source_crops,int(x['id'][6:]),skin,s)
   rec['arms'][a]=v
  rows.append(rec)
 held=[x for x in rows if x['id'].startswith('held')];assert len(held)==24;read={a:{'meanEdgeContactRate':float(np.mean([x['arms'][a]['edgeContactRate']for x in held])),'meanDarkContrastP10':float(np.mean([x['arms'][a]['darkFeatureContrastP10']for x in held if x['arms'][a]['darkFeatureContrastP10'] is not None])),'meanSmallShadeComponents':float(np.mean([x['arms'][a]['shadeFaceComponents']['smallUnder16']for x in held]))}for a in 'AB'}
 absent=sum(x['arms']['A']['edgeContactRate'] is None or x['arms']['B']['edgeContactRate'] is None for x in held);diff=[x['arms']['B']['darkFeatureContrastP10']-x['arms']['A']['darkFeatureContrastP10']for x in held if x['arms']['A']['darkFeatureContrastP10']is not None and x['arms']['B']['darkFeatureContrastP10']is not None];g1=(absent==0 and read['B']['meanEdgeContactRate']<=.85*read['A']['meanEdgeContactRate'] and len(diff)>0 and min(diff)>=-10 and read['B']['meanDarkContrastP10']>=read['A']['meanDarkContrastP10']-3)
 design=[x for x in rows if x['id']in ('source190','source210')];da={a:{k:float(np.mean([x['arms'][a]['historicalDesign'][k]for x in design]))for k in ('balancedAccuracy','shadeIoU','accuracy')}for a in 'AB'};g2=da['B']['balancedAccuracy']>=da['A']['balancedAccuracy']+.05
 r,l,nr,nl=rr['sweep'];face=r|l;assert r.sum() and l.sum();sr=[];last={};first={}
 for t in data['sweep']:
  x={'yaw':t['yaw']}
  for a in 'AB':
   s,skin=shade(decode(t[a]));assert np.array_equal(skin,os['sweep']==1)
   q={'faceShadeFraction':fr(s[face]),'leftShadeFraction':fr(s[l]),'rightShadeFraction':fr(s[r]),'noseLeftShadeFraction':fr(s[nl]),'noseRightShadeFraction':fr(s[nr]),'adjacentChangeFraction':None if a not in last else fr((s^last[a])[face])}
   if a not in first:first[a]=s
   last[a]=s;x[a]=q
  sr.append(x)
 assert len(sr)==73 and sr[0]['yaw']==-180 and sr[-1]['yaw']==180
 sweep={}
 for a in 'AB':
  y=[x[a]['faceShadeFraction']for x in sr];z=[x[a]['adjacentChangeFraction']for x in sr[1:]]
  sweep[a]=dict(span=float(max(y)-min(y)),min=float(min(y)),max=float(max(y)),maxAdjacentChange=float(max(z)),meanAdjacentChange=float(np.mean(z)),endpointExact=bool(np.array_equal(first[a],last[a])))
  sweep[a]['sideDirectionalContrasts']={str(t):float(q[a]['rightShadeFraction']-q[a]['leftShadeFraction'] if t<0 else q[a]['leftShadeFraction']-q[a]['rightShadeFraction'])for t in(-75,75)for q in sr if q['yaw']==t}
 g3=sweep['B']['span']>=.35 and sweep['B']['span']>=.8*sweep['A']['span'] and min(sweep['B']['sideDirectionalContrasts'].values())>=.15 and face.sum()>0
 g4=sweep['B']['maxAdjacentChange']<=sweep['A']['maxAdjacentChange']+.03 and sweep['B']['meanAdjacentChange']<=sweep['A']['meanAdjacentChange']+.01 and sweep['B']['endpointExact']
 pose={}
 for a in 'AB':
  x=cases['poserest'][a];z=cases['poseco'][a];s,k=shade(decode(x['shade']));t,m=shade(decode(z['shade']));valid=binary_erosion(k&m,structure=E);u=decode(x['color']);v=decode(z['color']);delta=abs(u[valid].astype(float)-v[valid]);rest=next(q['arms'][a]for q in rows if q['id']=='poserest');fixed=next(q['arms'][a]for q in rows if q['id']=='posefixed')
  pose[a]=dict(commonSkinInteriorPixels=int(valid.sum()),coRotationClassAgreement=fr((s==t)[valid]),coRotationRGBMAE=float(delta.mean()),fixedWorldPoseFaceShadeFractionChange=float(abs(fixed['trueFaceShadeFraction']-rest['trueFaceShadeFraction'])),restFaceShadeFraction=rest['trueFaceShadeFraction'],fixedWorldFaceShadeFraction=fixed['trueFaceShadeFraction'])
 g5=all(v['commonSkinInteriorPixels']>1000 and v['coRotationClassAgreement']>=.999 and v['coRotationRGBMAE']<=.5 for v in pose.values()) and pose['B']['fixedWorldPoseFaceShadeFractionChange']>=.05
 g6=all(x['actualRawAttributeExact']for x in rows0) and len(rows0)==15 and all(x['sameRestoredPixels'] and x['sameFreshPixels']for x in stock) and data['originalOtherMaterialsRestored']
 gates=dict(G1_readability=bool(g1),G2_sourceDesign=bool(g2),G3_dynamicResponse=bool(g3),G4_transition=bool(g4),G5_pose=bool(g5),G6_stock=bool(g6))
 q=dict(scope=P['decision'],sourceGLBSHA256=h,frozenSHA256=sha(D/'frozen.json'),nativePrivatePixelReceiptSHA256=sha(O/'stock-pixels-private.json'),actualNativeGeometry=rows0,actualStockDefault=stock,originalMaterialsRestored=data['originalOtherMaterialsRestored'],conditionRows=rows,heldReadability=read,heldDarkContrastWorstDifference=float(min(diff))if diff else None,heldDarkContrastPairedCount=len(diff),sourceDesignCheck=da,sweepRows=sr,sweepAggregate=sweep,frontTrueFacePixels=int(face.sum()),pose=pose,numericGates=gates,numericPass=sum(gates.values()),numericGateCount=len(gates))
 dump(O/'result.json',q);print('FINAL',gates,'READ',read,'worst contrast',q['heldDarkContrastWorstDifference'],'DESIGN',da,'SWEEP',sweep,'POSE',pose,flush=True)
if __name__=='__main__':main()
