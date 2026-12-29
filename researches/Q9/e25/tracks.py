"""Fixed real source-assisted hip material-track measurement on native GLB source/target."""
from native import *
V=np.load(D/'qualification-private.npz');G=np.load(D/'qualification-dense-private.npz')
def setup(source,A,active):
 def maprows(z,i):
  r=np.searchsorted(z['ids'],i);assert np.array_equal(z['ids'][r],i);return r
 vi=V['ids'][V['ok']];i=maprows(A,vi);S=G['ok'];f=A['F'][G['targetFace'][S]];a=G['alpha'][S];si=V['face'][V['ok']];sb=V['bary'][V['ok']];di=G['sourceFace'][S];db=G['bary'][S]
 act=maprows(A,active);restS,restA=pose(source),pose(A);ms=matrices(source);ma=matrices(A)
 # physical source faces and target faces retain original archival IDs and order.
 tracks=[]
 for label,ai,b0,sf,sb0 in [('vertices',i[:,None],np.ones((len(i),1)),si,sb),('dense',f,a,di,db)]:
  sfi=source['F'][sf];sref=np.einsum('ni,nij->nj',sb0,restS[sfi]);aref=np.einsum('ni,nij->nj',b0,restA[ai]);sw=np.einsum('ni,nij->nj',sb0,source['W'][sfi]);tracks.append({'name':label,'targetRows':ai,'targetAlpha':b0,'sourceRows':sfi,'sourceBeta':sb0,'sourceWeights':sw,'sourceRest':sref,'targetRest':aref,'restOffset':aref-sref})
 return tracks,act,restS,restA,ms,ma
def observations(source,target,tracks,clip,restS,restA,ms,ma,act=None):
 s=pose(source,clip);a=pose(target,clip);ss=matrices(source,clip);mm=matrices(target,clip);D0=(mm[1]-mm[0])-(ma[1]-ma[0]);diff=target['rawP']@D0[:3,:3].T+D0[:3,3];out={}
 for t in tracks:
  targetPose=np.einsum('ni,nij->nj',t['targetAlpha'],a[t['targetRows']]);sourcePose=np.einsum('ni,nij->nj',t['sourceBeta'],s[t['sourceRows']]);rot=np.einsum('nj,jab->nab',t['sourceWeights'],ss[:,:3,:3]-ms[:,:3,:3]);truth=(sourcePose-t['sourceRest'])+np.einsum('nij,nj->ni',rot,t['restOffset']);pred=targetPose-t['targetRest']
  x={'residual':(truth-pred)*1000,'truth':truth,'pred':pred}
  if act is not None:
   lookup={int(i):j for j,i in enumerate(act)};Z=np.zeros((len(pred),3,len(act)))
   for row in range(len(pred)):
    for u,v in zip(t['targetRows'][row],t['targetAlpha'][row]):
     if int(u)in lookup:Z[row,:,lookup[int(u)]]+=v*diff[u]*1000
   x['A']=Z.reshape(-1,len(act))
  out[t['name']]=x
 return out
