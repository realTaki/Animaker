"""Original lawful native FBX Body shape payloads and actual serialized author clip evidence; no candidate."""
from pathlib import Path
import sys,hashlib,json,collections,re,zipfile,tarfile,numpy as np
from scipy.spatial.transform import Rotation
S=Path('ANIMAKE_LOCAL_PATHS/e82/p004');R=Path('ANIMAKE_LOCAL_PATHS/e82/p001');sys.path[:0]=[str(S),str(R)]
from donor_probe import FBX,text,properties,polies,raw_zip,mesh_data
D=Path(__file__).resolve().parent
CASES={'Akane':{'zip':'akane_ver1.0.zip','archiveSHA':'eedd44f313915ebec25be135aa33c0844433b257324f0f07999a202914560518','fbx':'PC_akane.fbx','SHA':'664dddfd2eb1d262cf4925de4c657b789975b236842d73c8b9cc22cf0b9f89f7','clips':{'F00_blink.anim':'53c28f1d0f8aa8b9e70f8c7ca4990d677fef49bdf6a2000e8e7e0606b485f8e7','F12_HACHU.anim':'2f4b0c96bec460091eca645b9dfa00d28442d096a24963354873b10bc93be254'},'V':4077,'T':6754},'Sick':{'zip':'Sick_v1.1.zip','archiveSHA':'6748f6429066febdb889021279dd23df7208e83c905dc027c4d9fb43fc28fab8','fbx':'Sick.fbx','SHA':'320ed1613cef3ff2aba3445ece04839eb4ff9d210a00071d13f809d795a2c074','clips':{'Blink_Enable.anim':'847d5b7f6ba9cda146984937adfaaa86c095093c6c1f09de0f439fcce82b8861','FaceEmote_Emote 04.anim':'c319c1ca699192de894650d18b0a98dfafca7d54944993f16e0bc4df9f60845d'},'V':10286,'T':18234}}
FIELDS=('Indexes','Vertices','Normals')
sha=lambda b:hashlib.sha256(b).hexdigest()
ah=lambda x:sha(np.ascontiguousarray(x).tobytes())
hf=lambda p:sha(Path(p).read_bytes())
def wr(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def serial(x):
 if isinstance(x,bytes):return {'bytesHex':x.hex()}
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,(str,int,float,bool,type(None))):return x
 raise ValueError(type(x))
def nonarraytree(x):
 return {'name':x.name,'props':[serial(p)for p in x.props],'children':[nonarraytree(v)for v in x.kids]}
def payload_bytes(arr):
 a=np.ascontiguousarray(arr);return {'dtype':a.dtype.str,'shape':list(a.shape),'bytes':a.nbytes,'sha256':ah(a)},a.tobytes()
def signature(record):
 return tuple((r['dtype'],tuple(r['shape']),r['sha256'])for r in record['fieldMeta'])
def parse_clip(raw):
 s=raw.decode('utf8');empty={k:bool(re.search(r'^  '+k+r': \[\]$',s,re.M))for k in ('m_RotationCurves','m_CompressedRotationCurves','m_EulerCurves','m_PositionCurves','m_ScaleCurves','m_PPtrCurves','m_Events')};assert all(empty.values()),empty
 def parse(t):
  curves={}
  for v in re.split(r'^  - serializedVersion: 2\s*$',t,flags=re.M)[1:]:
   k=re.search(r'^    attribute: (.*)$',v,re.M)[1];k=json.loads(k)if k.startswith('"')else k;assert k.startswith('blendShape.');k=k[11:];p=re.search(r'^    path: (.*)$',v,re.M)[1];typ=int(re.search(r'^    classID: (\d+)$',v,re.M)[1]);assert p=='Body'and typ==137 and k not in curves
   def val(n,c=float):return [c(x)for x in re.findall(r'^        '+n+r': (.+)$',v,re.M)]
   t,q,ins,outs,w,tmode=val('time'),val('value'),val('inSlope'),val('outSlope'),val('weightedMode',int),val('tangentMode',int)
   assert len(t)==len(q)==len(ins)==len(outs)==len(w)==len(tmode)>=1 and np.isfinite([t,q,ins,outs]).all()and np.all(np.diff(t)>0)and set(w)=={0}
   assert len(t)==1 or set(tmode)=={136};curves[k]={'time':t,'valuePercent':q,'inSlopePercentPerSecond':ins,'outSlopePercentPerSecond':outs,'weightedMode':w,'tangentMode':tmode,'path':p,'classID':typ}
  return curves
 a=parse(s.split('m_FloatCurves:\n',1)[1].split('\n  m_PPtrCurves:')[0]);b=parse(s.split('m_EditorCurves:\n',1)[1].split('\n  m_EulerEditorCurves:')[0]);assert a==b and a
 return a,empty
def source_clip_info(k,spec):
 paths={};assets={};
 with zipfile.ZipFile(S/'private'/spec['zip'])as z,z.open(next(p for p in z.namelist()if p.endswith('.unitypackage')))as f,tarfile.open(fileobj=f,mode='r|gz')as t:
  for m in t:
   if not m.isfile():continue
   q,_,ext=m.name.partition('/')
   if ext=='pathname'and m.size<4096:paths[q]=t.extractfile(m).read().decode(errors='replace')
   if ext=='asset'and 0<m.size<1e6:
    b=t.extractfile(m).read()
    if b.startswith(b'%YAML')and b'AnimationClip:'in b:assets[q]=b
 out={}
 for clip,h in spec['clips'].items():
  matches=[q for q,p in paths.items()if p.endswith('/'+clip)];assert len(matches)==1
  q=matches[0];b=assets[q];assert sha(b)==h
  c,e=parse_clip(b);out[clip]={'path':paths[q],'sourceSHA':h,'emptyOtherCurves':e,'curves':c}
 return out
def source(k):
 spec=CASES[k];assert hf(S/'private'/spec['zip'])==spec['archiveSHA'];raw=raw_zip(spec['zip'],spec['fbx']);assert sha(raw)==spec['SHA'];f=FBX(raw);ob={x.props[0]:x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};inc=collections.defaultdict(list)
 for x in f.tree('Connections').kids:
  if x.name=='C'and len(x.props)>=3 and all(isinstance(z,int)for z in x.props[1:3]):inc[x.props[2]].append(x.props[1])
 def kids(x,n,sub=None):return [ob[y]for y in inc[x]if y in ob and ob[y].name==n and(sub is None or text(ob[y].props[2])==sub)]
 m=next(x for x in ob.values()if x.name=='Model'and text(x.props[1])=='Body');g=kids(m.props[0],'Geometry','Mesh')[0];p=properties(m);rot=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);sc=np.array(p.get('Lcl Scaling',[1,1,1]));P=rot.apply(g.value('Vertices').reshape(-1,3)*sc)+np.array(p.get('Lcl Translation',[0,0,0]));F=polies(g.value('PolygonVertexIndex'));T=np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)])
 assert (len(P),len(T))==(spec['V'],spec['T'])
 rec=[];payloads=[];skin=[]
 for x in kids(g.props[0],'Deformer','Skin'):
  for c in kids(x.props[0],'Deformer','Cluster'):
   skin.append({'name':text(c.props[1]),'meta': {n:payload_bytes(c.value(n))[0]for n in ('Indexes','Weights','Transform','TransformLink')if isinstance(c.value(n),np.ndarray)}})
 for b in kids(g.props[0],'Deformer','BlendShape'):
  for c in kids(b.props[0],'Deformer','BlendShapeChannel'):
   ss=kids(c.props[0],'Geometry','Shape');assert len(ss)==1;z=ss[0];assert tuple(x.name for x in c.kids)==('Version','DeformPercent','FullWeights')and tuple(x.name for x in z.kids)==('Properties70','Version',*FIELDS)
   ix,v,n=[z.value(n)for n in FIELDS];w=c.value('FullWeights')
   assert (ix.dtype.str,v.dtype.str,n.dtype.str,w.dtype.str)==('<i4','<f8','<f8','<f8')and len(ix)>0 and len(ix)==len(w) and len(v)==len(n)==3*len(ix) and len(ix)==len(np.unique(ix))and ix.min()>=0 and ix.max()<len(P)and np.all(w==100)and np.isfinite(v).all()and np.isfinite(n).all()
   fm,fb=zip(*(payload_bytes(a)for a in (ix,v,n)));wm,wb=payload_bytes(w)
   rr={'name':text(c.props[1]),'blendShapeParentID':int(b.props[0]),'channelProps':[serial(x)for x in c.props],'channelOtherChildren':[nonarraytree(x)for x in c.kids if x.name!='FullWeights'],'shapeProps':[serial(x)for x in z.props],'shapeOtherChildren':[nonarraytree(x)for x in z.kids if x.name not in FIELDS],'fieldMeta':list(fm),'fullWeightsMeta':wm,'nativeNonzeroDP':bool(np.any(v))}
   rec.append(rr);payloads.append((tuple(fb),wb))
 assert len({x['name']for x in rec})==len(rec);native=mesh_data(raw)['Body'];assert np.array_equal(P,native['P'])and np.array_equal(T,native['T'])and {x['name']for x in rec}==set(native['shapes'])
 for rr,(bs,w) in zip(rec,payloads):
  ix,v,n=[np.frombuffer(b,dtype=x['dtype']).reshape(x['shape'])for x,b in zip(rr['fieldMeta'],bs)];d=np.zeros_like(P);d[ix]=rot.apply(v.reshape(-1,3)*sc);assert np.array_equal(d,native['shapes'][rr['name']])
 clips=source_clip_info(k,spec);names={x['name']for x in rec}
 for z in clips.values():assert set(z['curves'])<=names
 attrs={'P':ah(P),'T':ah(T),'UV':ah(native['TU']),'N':ah(native['TN']),'nativeSkin':skin,'nativeModelProps':[serial(x)for x in m.props],'nativeGeometryProps':[serial(x)for x in g.props]}
 return dict(spec=spec,P=P,T=T,rot=rot,sc=sc,records=rec,payloads=payloads,clips=clips,native=native,attrs=attrs)
def pos_delta(s,r,parts):
 ix,v,n=[np.frombuffer(b,dtype=x['dtype']).reshape(x['shape'])for x,b in zip(r['fieldMeta'],parts)];d=np.zeros_like(s['P']);d[ix]=s['rot'].apply(v.reshape(-1,3)*s['sc']);return d
def clip_weights(c,t,names):
 def val(q):
  x=q['time'];y=q['valuePercent'];m=q['outSlopePercentPerSecond'];n=q['inSlopePercentPerSecond']
  if len(x)==1:return y[0]/100
  i=int(np.clip(np.searchsorted(x,t,side='right')-1,0,len(x)-2));h=x[i+1]-x[i];u=np.clip((t-x[i])/h,0,1);u2=u*u;u3=u2*u
  return ((2*u3-3*u2+1)*y[i]+(u3-2*u2+u)*h*m[i]+(-2*u3+3*u2)*y[i+1]+(u3-u2)*h*n[i+1])/100
 return np.asarray([val(c[n])if n in c else 0. for n in names])
def metadata_summary(s):
 by=collections.defaultdict(list)
 for i,r in enumerate(s['records']):by[signature(r)].append(i)
 for ix in by.values():assert all(s['payloads'][i][0]==s['payloads'][ix[0]][0]for i in ix)
 rr=s['records'];pp=s['payloads'];names=[x['name']for x in rr]
 gr=[{'names':[names[i]for i in ix],'nativeEncodedRows':rr[ix[0]]['fieldMeta'][0]['shape'][0],'actualNonzeroDP':rr[ix[0]]['nativeNonzeroDP'],'payloadFieldsMeta':rr[ix[0]]['fieldMeta']}for ix in by.values()if len(ix)>1]
 p=sum(sum(len(b)for b in x[0])for x in pp);u=sum(sum(len(b)for b in pp[ix[0]][0])for ix in by.values());ww=sum(len(x[1])for x in pp)
 ali={n for z in gr if z['actualNonzeroDP']for n in z['names']};cc={}
 for k,z in s['clips'].items():
  c=z['curves'];a={n for n,row in c.items()if any(v!=0 for v in row['valuePercent'])};v=set(c)&ali
  cc[k]={'actualClipPath':z['path'],'actualSourceClipSHA':z['sourceSHA'],'actualSourceFloatAndEditorCurvesExact':True,'otherCurvesEmpty':z['emptyOtherCurves'],'actualNativeBodyCurveCount':len(c),'actualNonzeroKeyNames':sorted(a),'actualAliasNonzeroKeyNames':sorted(a&ali),'actualAliasBoundKeyNames':sorted(v),'actualKnotCount':sum(len(x['time'])for x in c.values()),'actualCommonKnotTimes':sorted({p for x in c.values()for p in x['time']}),'actualSourceFullCurveSHA':sha(json.dumps(c,ensure_ascii=True,separators=(',',':')).encode())}
 return {'actualNativeOriginalSourceAttrs':s['attrs'],'actualSourceFBXSHA':s['spec']['SHA'],'actualSourceArchiveSHA':s['spec']['archiveSHA'],'actualOriginalNativeVT':[len(s['P']),len(s['T'])],'actualNativeChannelCount':len(rr),'actualSourceAllRecordsSHA':sha(json.dumps(rr,ensure_ascii=True,separators=(',',':')).encode()),'actualNativeIndependentDPCrosscheckExact':True,'actualTypedFields':['<i4 sparse indices','<f8 encoded shape vertices','<f8 encoded shape normals'],'allOriginalFullWeights100':True,'actualDuplicateGroups':gr,'actualUniquePayloadCount':len(by),'actualRawSeparateFieldBytes':p,'actualUniqueFieldBytes':u,'actualPerChannelFullWeightsBytes':ww,'actualSourceKnownDataSavingsFraction':(p-u)/(p+ww),'actualNativeOriginalClips':cc}
