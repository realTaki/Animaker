"""Actual exact source and narrowly public native GLB source-only duplicate IBM view qualification."""
from pathlib import Path
import json,hashlib,sys,collections,time
import numpy as np
D=Path(__file__).resolve().parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
sys.path.insert(0,str(R/'base/qa'))
from native_skin_palette import NativeGLB,refs,require
from posed_glb import PosedGLB
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();H=lambda b:hashlib.sha256(b).hexdigest();digest=lambda x:H(np.ascontiguousarray(x).tobytes());J=lambda p:json.loads(Path(p).read_text())
def dump(p,v):
 with Path(p).open('x')as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
SOURCE={'Pilot':{'path':R/'dist/pilot/anime-pilot.glb','sha':'debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede','nSkin':7,'nJoint':158},'Willow':{'path':R/'dist/willow/willow-wardrobe.glb','sha':'3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751','nSkin':215,'nJoint':198}}
CLI=Path('${ANIMAKE_PINNED_THREE_LIVE_VALIDATOR_ROOT}/three-live-cli');EXPECTED_CLI='776889c27ea298201d4336179a9a66ac2ebb4cedee2e311b1b142858ee0823ed'
def cfg():return J(D/'config.json')
def check_lock(n):
 for line in (D/n).read_text().splitlines():
  h,p=line.split(maxsplit=1);require(S(D/p)==h,'lock changed: '+p)
def view_refs(d):
 vref=collections.defaultdict(list)
 for i,a in enumerate(d['accessors']):vref[a['bufferView']].append(('accessor',i))
 for i,im in enumerate(d.get('images',[])):vref[im['bufferView']].append(('image',i))
 return vref
def actual_order(g):
 d=g.doc;order=sorted(range(len(d['bufferViews'])),key=lambda i:d['bufferViews'][i].get('byteOffset',0));cur=0;pad=0
 for v in order:
  x=d['bufferViews'][v];o=x.get('byteOffset',0);n=x['byteLength'];require(0<=o-cur<=3 and not any(g.buf[cur:o]),'source overlapping/nontrivial binary gap or nonzero padding');pad+=o-cur;cur=o+n
 require(0<=d['buffers'][0]['byteLength']-cur<=3 and not any(g.buf[cur:]),'final source BIN padding not qualified');return order,pad+d['buffers'][0]['byteLength']-cur
def analyze(data,role):
 g=NativeGLB(data);d=g.doc;K=d['skins'];A=d['accessors'];V=d['bufferViews'];sc=SOURCE[role]
 require(H(data)==sc['sha'],'source exact identity changed')
 require(len(K)==sc['nSkin'] and all(len(s['joints'])==sc['nJoint']for s in K),'actual native expected original skin domain changed')
 roles=collections.defaultdict(list)
 for obj,k in refs(d):roles[obj[k]].append(k)
 vr=view_refs(d);require(set(vr)==set(range(len(V))),'unknown or orphan source view')
 unused=sorted(set(range(len(A)))-set(roles));order,pad=actual_order(g)
 # A deliberately qualified identical actual complete ordered skin domain only,
 # retaining original skin ID and every inverseBindMatrices accessor ID.
 canonical=K[0]['inverseBindMatrices'];ca=A[canonical];cv=ca['bufferView'];raw=g.view(cv);roster=[];seen=set();skin0=K[0]
 for sid,s in enumerate(K):
  ai=s['inverseBindMatrices'];a=A[ai];vi=a['bufferView'];v=V[vi]
  require(s['joints']==skin0['joints']and s['skeleton']==skin0['skeleton'],'actual ordered source joint/skeleton mismatch')
  require(ai not in seen and roles[ai]==['inverseBindMatrices'] and vr[vi]==[('accessor',ai)],'actual selected IBM accessor/view not dedicated')
  require(a['componentType']==5126 and a['type']=='MAT4'and a['count']==sc['nJoint']and a.get('byteOffset',0)==0 and not a.get('normalized',False),'unqualified original IBM accessor descriptor')
  require(v['buffer']==0 and 'byteStride'not in v and 'target'not in v and v['byteLength']==a['count']*64,'unqualified actual tight original IBM view')
  require({k:x for k,x in a.items()if k!='bufferView'}=={k:x for k,x in ca.items()if k!='bufferView'},'same raw bind descriptor mismatch')
  require({k:x for k,x in v.items()if k!='byteOffset'}=={k:x for k,x in V[cv].items()if k!='byteOffset'},'original raw bind view schema mismatch')
  require(g.view(vi)==raw and np.array_equal(g.array(ai),g.array(canonical))and g.array(ai).tobytes()==raw,'actual duplicate raw inverse bind payload not byte-exact')
  seen.add(ai);roster.append({'skinID':sid,'originalAccessorID':ai,'originalViewID':vi,'actualRawPayloadSHA256':H(raw),'actualSourceNativeJointCount':a['count'],'actualViewBytes':v['byteLength'],'actualCanonicalAccessorID':canonical,'actualCanonicalViewID':cv,'isRedundantPayload':sid!=0})
 require(len({x['originalViewID']for x in roster})==len(K),'duplicate source IBM view already shared')
 return g,roster,order,pad,unused
if __name__=='__main__':pass
