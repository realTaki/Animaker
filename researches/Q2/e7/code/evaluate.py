"""Frozen held pixel/physical/native metrics from actual stock renders and actual candidate GLB."""
from common import *
import argparse,importlib.util,time,collections
from scipy.ndimage import binary_erosion,distance_transform_edt
def load(p):return json.loads(Path(p).read_text())
def boundary(m):return m&~binary_erosion(m,structure=np.ones((3,3),bool))
def metric(s,m):
 a=boundary(s);b=boundary(m);union=int((s|m).sum());inter=int((s&m).sum())
 if not a.any():return None
 if not b.any():return dict(source=int(s.sum()),actual=0,IoU=0.,meanContourPx=float(np.hypot(W,H)),sourceDirectedSignedPx=float(np.hypot(W,H)),actualDirectedSignedPx=float(np.hypot(W,H)))
 d0=distance_transform_edt(~a);d1=distance_transform_edt(~b);x=d0[b];y=d1[a]
 return dict(source=int(s.sum()),actual=int(m.sum()),IoU=inter/union,meanContourPx=float((x.mean()+y.mean())/2),actualDirectedSignedPx=float(np.mean(np.where(s[b],-x,x))),sourceDirectedSignedPx=float(np.mean(np.where(m[a],-y,y))))
def scopes(l):return {'union':(l>0)&(l<4),'dark':l==1,'white':l==2,'iris':l==3}
def cmp(s,m):return {k:metric(a,scopes(m)[k])for k,a in scopes(s).items()}
def wts(y):
 a=[x['yaw']for x in P['trueSourceCamera']['fixedTrainingAnchors']];w=np.zeros(3)
 if y<=a[0]:w[0]=1
 elif y>=a[2]:w[2]=1
 else:
  k=0 if y<a[1]else 1;t=(y-a[k])/(a[k+1]-a[k]);t=t*t*(3-2*t);w[k]=1-t;w[k+1]=t
 return w
def morph(g,j,b,oldBlink,yaw=None):
 p=g['P'].copy();names=g['m'].get('extras',{}).get('targetNames',[])
 for k,n in enumerate(names):
  w=oldBlink if n=='Blink' else wts(yaw)[int(n[-1])] if yaw is not None and n.startswith('Q2e7Yaw') else 0.
  if w:p+=w*arr(j,b,g['p']['targets'][k]['POSITION'])
 K=g['K'];return np.einsum('vij,vj->vi',K[:,:3,:3],p)+K[:,:3,3]
def canonical_gate(path):
 assert sha(path)=='21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8';spec=importlib.util.spec_from_file_location('strict',path);g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g);return g
def physical(j,b,c,d,strict):
 M=world(j);M2=world(c);assert np.array_equal(M,M2);ns=[322,333,334,335];A={n:geom(j,b,M,n)for n in ns};C={n:geom(c,d,M2,n)for n in ns}
 shapes=[];tris=[];chosen=[];counts=[];offset=0
 for n in ns:
  a=A[n];z=C[n];assert np.array_equal(a['F'],z['F']);nm=z['m']['extras']['targetNames'];delta=np.array([arr(c,d,z['p']['targets'][nm.index('Q2e7Yaw'+str(i))]['POSITION'])for i in range(3)]);changed=np.any(delta!=0,axis=(0,2));sel=changed[a['F']].any(1);tris.append(a['F']+offset);chosen.append(sel);offset+=len(a['P']);counts.append(dict(node=n,V=len(a['P']),T=len(a['F']),affectedFaces=int(sel.sum())))
 F=np.concatenate(tris);s=np.concatenate(chosen);rows=[];a0=P['trueSourceCamera']['fixedTrainingAnchors'];angles=[a0[0]['yaw'],(a0[0]['yaw']+a0[1]['yaw'])/2,a0[1]['yaw'],(a0[1]['yaw']+a0[2]['yaw'])/2,a0[2]['yaw']]
 for yaw,blink in [(y,0.)for y in angles]+[(45.,1.)]:
  t0=time.monotonic();pa=np.concatenate([morph(A[n],j,b,blink)for n in ns]);pc=np.concatenate([morph(C[n],c,d,blink,yaw)for n in ns]);t=pa[F];u=pc[F];n0=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n1=np.cross(u[:,1]-u[:,0],u[:,2]-u[:,0]);l0=np.linalg.norm(n0,axis=1);l1=np.linalg.norm(n1,axis=1);ok=s&(l0>1e-12);ratio=l1[ok]/l0[ok];dot=np.sum(unit(n0[ok])*unit(n1[ok]),axis=1);degA=set(np.flatnonzero(l0<=1e-12));degC=set(np.flatnonzero(l1<=1e-12));pairsA=set(map(tuple,strict.exact(pa,F,s).tolist()));pairsC=set(map(tuple,strict.exact(pc,F,s).tolist()));rows.append(dict(yaw=yaw,blink=blink,strictA=len(pairsA),strictC=len(pairsC),newStrict=len(pairsC-pairsA),removedStrict=len(pairsA-pairsC),newDegenerate=len(degC-degA),minFacetDot=float(dot.min()),minAreaRatio=float(ratio.min()),maxVertexDeltaMetres=float(np.linalg.norm(pc-pa,axis=1).max()),seconds=time.monotonic()-t0));print('PHYSICAL',rows[-1],flush=True)
 maxstep=0.
 for n in [322]+P['native']['near']:
  z=geom(c,d,M2,n);nm=z['m']['extras']['targetNames'];dx=np.asarray([np.einsum('vij,vj->vi',z['K'][:,:3,:3],arr(c,d,z['p']['targets'][nm.index('Q2e7Yaw'+str(i))]['POSITION']))for i in range(3)])
  for a in range(96):dp=np.einsum('k,kvi->vi',wts(a+1)-wts(a),dx);maxstep=max(maxstep,float(np.linalg.norm(dp,axis=1).max()))
 return {'scope':'Actual indexed original head+sclera+limbus+blue physical arrays, chosen source affected faces against same physical union; no full head or decorative crossing claim','counts':counts,'rows':rows,'maxDriverAdjacentVertexMetres':maxstep}
def provenance(j,b,c,d):
 keys=set(j)|set(c);exclude={'buffers','bufferViews','accessors','meshes','animations'};assert keys==set(j)==set(c)
 same=all(j[k]==c[k]for k in keys-exclude) and d[:len(b)]==b and j['accessors']==c['accessors'][:len(j['accessors'])] and j['bufferViews']==c['bufferViews'][:len(j['bufferViews'])]
 changed={j['nodes'][n]['mesh']for n in [322]+P['native']['near']};exact=True
 for k,(a,z)in enumerate(zip(j['meshes'],c['meshes'])):
  if k not in changed:exact&=a==z;continue
  for p,q in zip(a['primitives'],z['primitives']):
   p0={v:x for v,x in p.items()if v!='targets'};q0={v:x for v,x in q.items()if v!='targets'};exact&=p0==q0 and p.get('targets',[])==q['targets'][:len(p.get('targets',[]))] and len(q['targets'])==len(p.get('targets',[]))+3
  old=a.get('weights',[]);exact&=z['weights']==old+[0.,0.,0.]
  exact&=z['extras']['targetNames']==a.get('extras',{}).get('targetNames',[])+['Q2e7Yaw0','Q2e7Yaw1','Q2e7Yaw2']
  exact&=all(a[t]==z[t]for t in a if t not in ('primitives','weights','extras'))
 row=[];padded=0;allch=0
 for a,z in zip(j['animations'],c['animations']):
  assert a['name']==z['name'] and len(a['channels'])==len(z['channels']) and a['samplers']==z['samplers'][:len(a['samplers'])]
  for x,y in zip(a['channels'],z['channels']):
   n=x['target']['node'];assert x['target']==y['target'];allch+=1;s=a['samplers'][x['sampler']];t=z['samplers'][y['sampler']]
   if x['target']['path']=='weights'and j['nodes'][n].get('mesh') in changed:
    old=len(j['meshes'][j['nodes'][n]['mesh']]['primitives'][0]['targets']);aa=arr(j,b,s['output']).reshape(-1,old);bb=arr(c,d,t['output']).reshape(-1,old+3);exact&=np.array_equal(aa,bb[:,:old]) and np.all(bb[:,old:]==0) and s['input']==t['input'] and s.get('interpolation','LINEAR')==t.get('interpolation','LINEAR');padded+=1
   else:exact&=x==y and s==t
 return dict(originalSourceMetadataAndBinaryPrefixExact=bool(same),allOldMeshPrimitiveDataMorphPayloadAndClipsExact=bool(exact),allOriginalNativeChannels=allch,repaddedWeightChannels=padded,originalNativeClips=len(j['animations']))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',required=True,type=Path);ap.add_argument('--strict-gate',required=True,type=Path);a=ap.parse_args();D0=D/'candidate';freeze=load(D0/'freeze.json');assert all(sha(D/k)==v for k,v in freeze['files'].items());out=D/'evaluation';assert not(out/'result.json').exists()
 j,b,h=glb(a.source,P['nativeGlbSha256']);c,d,ch=glb(D0/'C-yaw-native.glb');p=provenance(j,b,c,d)
 stock=load(out/'stock-receipt.json');blink=load(out/'blink-receipt.json');assert stock['mode']=='held' and blink['mode']=='blink' and stock['sourceActions']==stock['candidateActions']==blink['sourceActions']==blink['candidateActions']
 q=stock['rows'];assert len(q)==7 and len(blink['rows'])==5;im=np.asarray(Image.open(out/'actual-stock.png').convert('RGB'));bi=np.asarray(Image.open(out/'actual-blink.png').convert('RGB'));assert im.shape==(6*H,7*W,3)and bi.shape==(6*H,5*W,3)
 rows=[];frames=[0,25,35,50,65,72,80];held=set(P['trueSourceCamera']['heldFrames'])
 for i,f in enumerate(frames):
  f0=D/('held'if f in held else 'train')/f'source-{f:03d}.png';s=source_label(f0,f);y=camera(f)['roi'];raw=np.asarray(Image.open(f0).convert('RGB'));m=np.zeros((H,W),bool);m[y[1]:y[3],y[0]:y[2]]=True;rawlabel=label(raw,m);arms={}
  for k,arm in enumerate('ABC'):
   rgb=im[(2*k)*H:(2*k+1)*H,i*W:(i+1)*W];owner=ids(im[(2*k+1)*H:(2*k+2)*H,i*W:(i+1)*W]);owner=np.where(owner<4,owner,0);actualRGB=label(rgb,owner>0)
   arms[arm]=dict(semantic=cmp(s,owner),colorProxy=cmp(s,actualRGB),actualNearClassCounts=np.bincount(owner.ravel(),minlength=4).tolist())
  rows.append(dict(frame=f,held=bool(f in held),yaw=camera(f)['yaw'],sourceSHA256=sha(f0),sourceCleanRetention=float((s>0).sum()/max(1,(rawlabel>0).sum())),arms=arms))
 agg={}
 for a0 in 'ABC':
  agg[a0]={}
  for scope in ('semantic','colorProxy'):
   agg[a0][scope]={}
   for k in ('union','iris','dark','white'):
    x=[r['arms'][a0][scope][k]for r in rows if r['held'] and r['arms'][a0][scope][k] is not None]
    agg[a0][scope][k]=dict(meanContourPx=float(np.mean([v['meanContourPx']for v in x])),meanIoU=float(np.mean([v['IoU']for v in x])),frames=len(x))
 score=lambda a0:np.mean([agg[a0]['semantic'][x]['meanContourPx']for x in ('union','iris')]);like=score('C')<=.85*score('A') and all(agg['C']['semantic'][k]['meanContourPx']<=agg['A']['semantic'][k]['meanContourPx']+.8 for k in ('dark','white'))
 print('HELD',agg,'C gain',float(1-score('C')/score('A')), 'gate',bool(like),flush=True)
 sweep=stock['sweep'];assert len(sweep)==97;s0=[v for v in sweep[1:]];alljump=all(x['C']['jump']['centroid'] is not None and (x['A']['jump']['centroid'] is None or x['C']['jump']['centroid']<=x['A']['jump']['centroid']+2)for x in s0)
 nodrop=all(not(x['A']['counts'][1]+x['A']['counts'][2]+x['A']['counts'][3]>0 and sum(x['C']['counts'][1:4])==0)for x in sweep)
 knots=[x['yaw']for x in P['trueSourceCamera']['fixedTrainingAnchors']];ki=[i for i in range(1,97) if min(abs(i-k)for k in knots)<=2];knot=all(sweep[i]['C']['jump']['fraction']<=sweep[i]['A']['jump']['fraction']+.15 for i in ki)
 ph=physical(j,b,c,d,canonical_gate(a.strict_gate));gphys=all(x['newStrict']==0 and x['newDegenerate']==0 and x['minFacetDot']>0 and x['minAreaRatio']>=.20 for x in ph['rows']);gtrans=alljump and nodrop and knot and ph['maxDriverAdjacentVertexMetres']<=.0015
 blinkRows=blink['rows'];assert [x['t']for x in blinkRows]==P['native']['blinkTimesSeconds'];open_=blinkRows[0];closed=blinkRows[2];Aclose=sum(closed['A'][2:4]);Cclose=sum(closed['C'][2:4]);Copen=sum(open_['C'][2:4]);gblink=Cclose<=max(5,Aclose+5) and Cclose<=.1*Copen and blink['reopen']['C']['count']==0
 def default(x):return x['defaultColor']['channels']==0 and x['defaultId']['count']==0
 gblink&=all(default(x)for x in blinkRows)
 gp=all(v for k,v in p.items()if k in ('originalSourceMetadataAndBinaryPrefixExact','allOldMeshPrimitiveDataMorphPayloadAndClipsExact'))and all(default(x)for x in q) and all(default(x)for x in blinkRows) and all(x['mouthB']==0 and x['mouthC']==0 for x in q) and len(stock['sourceActions'])==13
 g={'likeness':bool(like),'transition':bool(gtrans),'blink':bool(gblink),'physical':bool(gphys),'portability':bool(gp)}
 res=dict(scope=P['scope'],freezeSHA256=sha(D0/'freeze.json'),nativeSourceSHA256=h,candidateSHA256=ch,sourceVideoSHA256=P['sourceVideoSha256'],stockCaptureSHA256=sha(out/'actual-stock.png'),blinkCaptureSHA256=sha(out/'actual-blink.png'),stockReceiptSHA256=sha(out/'stock-receipt.json'),blinkReceiptSHA256=sha(out/'blink-receipt.json'),provenance=p,rows=rows,heldAggregate=agg,CPrimaryRelativeGain=float(1-score('C')/score('A')),BPrimaryRelativeGain=float(1-score('B')/score('A')),physical=ph,transition={'allCentroidGuard':bool(alljump),'noDisappearance':bool(nodrop),'knotGuard':bool(knot),'rows':sweep},blink={'rows':blinkRows,'COpenActualInteriorPixels':Copen,'CClosedActualInteriorPixels':Cclose,'AClosedActualInteriorPixels':Aclose,'reopen':blink['reopen']},stockRows=q,actualNumericGates=g,numericPass=sum(g.values()),numericGateCount=len(g))
 dump(out/'result.json',res);print('FINAL',g,'blink',res['blink']['AClosedActualInteriorPixels'],Cclose,Copen, 'max step',ph['maxDriverAdjacentVertexMetres'],flush=True)
if __name__=='__main__':main()
