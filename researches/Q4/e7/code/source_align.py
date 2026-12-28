"""Read-only actual A vs source native keys, separate from fitting or held selection."""
from native import *
import argparse
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);a=p.parse_args()
 s,sb,h=glb(a.source,P['source']['glbSHA256']);d,db,dh=glb(D/'candidate'/'retarget.glb');S=Scene(s,sb);A=Scene(d,db);t,u=anim(s,sb,'Walk_Loop');tt,v=anim(d,db,'Q4e7_A_RestAxis_Walk');assert np.array_equal(t,tt)
 nodes=sorted({i for i,p in u});n=[s['nodes'][i]['name']for i in nodes];target=[A.nm[x]for x in n];maxp=maxr=0;root=S.nm['root'];root2=A.nm['root']
 for k in range(len(t)):
  x=S.world(u,k=k);y=A.world(v,k=k);p=x[nodes,:3,3]-x[root,:3,3];q=y[target,:3,3]-y[root2,:3,3];maxp=max(maxp,float(np.max(norm(p-q))));maxr=max(maxr,max(rotangle(x[i,:3,:3],y[j,:3,:3])for i,j in zip(nodes,target)))
 write(D/'evaluation'/'source-alignment.json',dict(scope='Actual common source native key pose alignment, excludes intentional common world root travel. Independent post-bake diagnostic.',sourceSHA256=h,candidateSHA256=dh,nativeKeys=len(t),commonAnimatedJoints=len(nodes),rootRelativePositionMaxMetres=maxp,rotationMaxDegrees=maxr))
 print('Actual A source motion root-relative position max m',maxp,'rotation max deg',maxr)
if __name__=='__main__':main()
