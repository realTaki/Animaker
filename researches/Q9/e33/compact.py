"""Single fixed native skin palette compaction; preserve all non-skin source semantics."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,time,numpy as np
from glb import GLB,S,SOURCE,refs,write
from qualify import grouping
D=Path(__file__).parent
def compact(g,plan,out):
 t0=time.monotonic();d=deepcopy(g.doc);old=d['skins'];bone=old[0]['joints'];rawIB=g.array(old[0]['inverseBindMatrices']);lookup={j:i for i,j in enumerate(bone)}
 # Existing bufferView payloads remain exactly, except views no longer referenced
 # by any retained standard accessor or image after remap.
 payload={i:g.view(i)for i in range(len(d['bufferViews']))}
 def append(a,x,templateView):
  x=np.ascontiguousarray(x);b=deepcopy(templateView);b.pop('byteOffset',None);b.pop('byteStride',None);b['byteLength']=x.nbytes
  bID=len(d['bufferViews']);d['bufferViews'].append(b);payload[bID]=x.tobytes()
  a=deepcopy(a);a.pop('byteOffset',None);a['bufferView']=bID;a['count']=len(x)
  if 'min'in a:a['min']=x.min(0).tolist()
  if 'max'in a:a['max']=x.max(0).tolist()
  i=len(d['accessors']);d['accessors'].append(a);return i
 newSkins=[]
 for pal in plan['actualProspectiveGroups']:
  at=old[0]['inverseBindMatrices'];a=d['accessors'][at];ibm=rawIB[[lookup[x]for x in pal]]
  j=append(a,ibm,d['bufferViews'][a['bufferView']]);newSkins.append({'joints':pal,'skeleton':old[0]['skeleton'],'inverseBindMatrices':j})
 for z in plan['actualOriginalSkinnedNodes']:
  n=d['nodes'][z['node']];assert n['mesh']==z['mesh'] and n['skin']==z['oldSkin'];a=d['meshes'][n['mesh']]['primitives'][0]['attributes'];j0=a['JOINTS_0'];J=g.array(j0);W=g.array(a['WEIGHTS_0']);globalIDs=np.array(old[n['skin']]['joints'])[J];pal=newSkins[z['group']]['joints'];idx={v:i for i,v in enumerate(pal)}
  mapped=np.zeros_like(J);active=W>0
  # Keep exact original slot order & weights; remap positive by global node
  mapped[active]=np.array([idx[x]for x in globalIDs[active]],dtype=J.dtype);assert np.array_equal(np.array(pal)[mapped][active],globalIDs[active])
  jdesc=d['accessors'][j0];new=append(jdesc,mapped,d['bufferViews'][jdesc['bufferView']]);a['JOINTS_0']=new;n['skin']=z['group']
 d['skins']=newSkins
 # Explicit standard accessor references only (qualified extensions have no refs).
 # Drop old bind and old JOINTS accessors only if truly unreferenced.
 used={o[k]for o,k in refs(d)};candidates=set(plan['actualOriginalJointAccessors'])|set(plan['actualOriginalBindAccessorsIDs']);drop=candidates-used
 acc=d['accessors'];keep=[i for i in range(len(acc))if i not in drop];amap={j:i for i,j in enumerate(keep)}
 for o,k in refs(d):o[k]=amap[o[k]]
 d['accessors']=[acc[i]for i in keep]
 droppedViewCandidates={acc[i]['bufferView']for i in drop};retainedRefs={a['bufferView']for a in d['accessors']}|{x['bufferView']for x in d.get('images',[])}
 dropViews=droppedViewCandidates-retainedRefs;bv=d['bufferViews'];keepViews=[v for v in range(len(bv))if v not in dropViews];vmap={v:i for i,v in enumerate(keepViews)}
 for a in d['accessors']:a['bufferView']=vmap[a['bufferView']]
 for x in d.get('images',[]):x['bufferView']=vmap[x['bufferView']]
 buf=bytearray();d['bufferViews']=[]
 for v in keepViews:
  buf.extend(b'\0'*((-len(buf))%4));b=deepcopy(bv[v]);b['byteOffset']=len(buf);buf.extend(payload[v]);d['bufferViews'].append(b)
 write(out,d,bytes(buf));q=GLB(out)
 return {'actualSourceSHA256':S(g.path),'actualCandidateSHA256':S(out),'actualSourceBytes':g.path.stat().st_size,'actualCandidateBytes':Path(out).stat().st_size,'actualSourceSkinCount':len(g.doc['skins']),'actualCandidateSkinCount':len(q.doc['skins']),'actualCandidateNativePaletteCounts':[len(s['joints'])for s in q.doc['skins']], 'actualOriginalAccessorDropCount':len(drop),'actualDroppedBufferViews':len(dropViews),'actualDroppedSourceViewBytes':sum(g.doc['bufferViews'][i]['byteLength']for i in dropViews if i<len(g.doc['bufferViews'])),'actualSourceViewPayloadsRetainedExactCount':sum(q.view(vmap[i])==payload[i]for i in keepViews if i<len(g.doc['bufferViews'])),'actualCompactionWallSeconds':time.monotonic()-t0}
if __name__=='__main__':
 for line in (D/'prereg.sha256').read_text().splitlines():
  h,p=line.split(maxsplit=1);assert S(D/p.strip())==h
 q=json.load(open(D/'qualification.json'))['actualRoles'];O=D/'candidates';O.mkdir(exist_ok=False);res={}
 for k,v in SOURCE.items():
  assert S(v['path'])==v['sha256'];g=GLB(v['path']);plan=grouping(g)
  assert all(plan[x]==q[k][x]for x in plan)
  res[k]=compact(g,plan,O/(k+'.glb'));print(k,res[k],flush=True)
 (D/'candidate-receipt.json').write_text(json.dumps({'scope':'One fixed standard native GLB palette compaction, source-only exact skin remap and data pruning. No art or geometry edits.','preregSHA256':S(D/'prereg.sha256'),'roles':res},indent=2)+'\n')
