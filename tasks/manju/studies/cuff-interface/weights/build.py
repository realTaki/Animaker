from pathlib import Path
import sys,json,hashlib,struct,copy,time
import numpy as np
repo,wd,oldfile,bfile=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(oldfile)=='4856b3e338cf88574ab98c35c82266bf6e4946ac28cec4c4214ba92da4c09be0'
assert sha(bfile)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476'
assert not (wd/'candidate.glb').exists()
for x in (wd/'prereg.sha256').read_text().splitlines():
 h,n=x.split('  ',1);assert sha(wd/n)==h,n
T=time.monotonic();old=PosedGLB(oldfile);b=PosedGLB(bfile)
phase=json.loads((wd/'preflight-retained.json').read_text())['restPhase'];prior=json.loads((wd/'prior-seam-build.json').read_text())
assert prior['candidateSHA']==sha(bfile)
doc=copy.deepcopy(b.doc);buf=bytearray(b.file.bin);rows=[]
def attrs(m,n):
 a=next(x for x in m.surfaces()if x[2]==n)
 return a,{k:m.array(v)for k,v in a[3]['attributes'].items()}
for q in prior['records']:
 side=q['side'];n=q['sleeve'];c=q['cuff'];_,a=attrs(old,n);brow,w=attrs(b,n);_,cw=attrs(b,c)
 ia=np.array(q['newExactSleeveSeamRows'],int);ib=np.array(q['newCuffRows'],int)
 assert len(a['POSITION'])==160 and len(w['POSITION'])==158 and np.array_equal(w['POSITION'][ia],cw['POSITION'][ib])
 assert np.array_equal(w['JOINTS_0'][ia],cw['JOINTS_0'][ib])and np.array_equal(w['WEIGHTS_0'][ia],cw['WEIGHTS_0'][ib])
 J=a['JOINTS_0'][140:160];W=a['WEIGHTS_0'][140:160];joint=w['JOINTS_0'][ia][0]
 assert np.all(J==joint)and np.all(w['JOINTS_0'][ia]==joint)and np.all(W[:,2:]==0)
 p=phase[side];aa=np.array(p['sleevePhaseRad']);bb=np.array(p['cuffPhaseRad']);assert np.all(np.diff(aa)>0)and np.all(np.diff(bb)>0)
 bb=(bb-aa[0])%(2*np.pi)+aa[0]
 f=np.interp(bb,np.r_[aa,aa[0]+2*np.pi],np.r_[W[:,0],W[0,0]])
 nw=w['WEIGHTS_0'].astype('<f4').copy();nw[ia,0]=f;nw[ia,1]=1-f
 assert np.array_equal(nw[:140],w['WEIGHTS_0'][:140])and np.max(abs(nw.sum(1)-1))<1e-6
 k=brow[3]['attributes']['WEIGHTS_0'];acc=copy.deepcopy(doc['accessors'][k]);acc.pop('byteOffset',None)
 off=len(buf);buf.extend(nw.tobytes());vi=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':nw.nbytes,'target':34962})
 acc['bufferView']=vi;ai=len(doc['accessors']);doc['accessors'].append(acc)
 p=doc['meshes'][doc['nodes'][brow[0]]['mesh']]['primitives'][brow[1]];p['attributes']['WEIGHTS_0']=ai
 rows.append({'side':side,'sleeve':n,'cuff':c,'sleeveRows':ia.tolist(),'cuffRows':ib.tolist(),'changedRows':int(np.any(nw!=w['WEIGHTS_0'],axis=1).sum()),'maximumForearmWeightDifference':float(np.max(abs(nw[ia,0]-w['WEIGHTS_0'][ia,0]))),'meanAbsoluteForearmWeightDifference':float(np.mean(abs(nw[ia,0]-w['WEIGHTS_0'][ia,0]))),'sourceJointIDs':joint.tolist()})
doc['buffers'][0]['byteLength']=len(buf);j=json.dumps(doc,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
data=struct.pack('<4sIII4s',b'glTF',2,28+len(j)+len(buf),len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf
out=wd/'candidate.glb';out.write_bytes(data);r={'A_sha256':sha(out),'B_sha256':sha(bfile),'C_old_weight_source_sha256':sha(oldfile),'rows':rows,'seconds':time.monotonic()-T}
(wd/'build.json').write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(r)
