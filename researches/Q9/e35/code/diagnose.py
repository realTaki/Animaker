"""Read-only physical mechanism witnesses from exact frozen held states; no candidate modification."""
from transfer import *
from strict_crossing_gate import exact
from render_views import Camera,raster,clay
from PIL import Image,ImageDraw,ImageFont
import collections
fr=json.loads((ROOT/'results/candidate-freeze.json').read_text());ev=json.loads((ROOT/'results/evaluation.json').read_text());assert ev['candidateFreezeSHA']==sha(ROOT/'results/candidate-freeze.json');A=np.load(D/'Mobile-source-private.npz');P,F=A['P'],A['F'];names=A['joints'].tolist();W=A['W'];src=PosedGLB(D/'Mobile-original-copy.glb');arms={a:PosedGLB(ROOT/f'candidate-private/{a}-transfer.glb')for a in 'AB'};ids,ii,FF,_=source_rows(src);m={'truth':src,**arms};q={a:state(z,ii,ids,'Finger_L_curl',.91,{'Hand_M'if a=='truth'else'Animake_transfer_Hand_M':1.})for a,z in m.items()};z={a:set(map(tuple,exact(v,F,np.ones(len(F),bool)).tolist()))for a,v in q.items()};new={a:z[a]-z['truth']for a in arms};assert all(len(new[a])==22 for a in arms)
# Source group names only, no raw vertex/shape data distributed.
def label(face):
    t=W[F[face]];summ=np.nansum(t,axis=0);return names[int(np.argmax(summ))]
rec={'actualHeldHandMState':'Finger_L_curl .91, full native Hand_M','nativeBaselineCount':len(z['truth']),'actualNewPairCounts':{a:len(b)for a,b in new.items()},'AandBNewPairIntersection':len(new['A']&new['B']),'eachArmAnatomicalPairLabelCounts':{},'actualSourceShapeFieldErrorMaxDiagnostic':{},'scope':'read-only same actual frozen held states, no replacement fit/score change'}
for a,x in new.items():rec['eachArmAnatomicalPairLabelCounts'][a]={' × '.join(k):int(v)for k,v in sorted(collections.Counter(tuple(sorted((label(i),label(j))))for i,j in x).items())}
# Find actual maximum independently in original native shape, label anatomical region.
k='LowerArm_M';n=state(src,ii,ids,morphs={k:1.});rest=state(src,ii,ids);mapping=np.load(ROOT/'candidate-private/associations.npz');native_disp=n-rest
for a,zmod in arms.items():
    v=state(zmod,ii,ids,morphs={'Animake_transfer_'+k:1.});e=np.linalg.norm(v-n,axis=1);i=int(e.argmax());top=names[int(np.nanargmax(W[i]))];rec['actualSourceShapeFieldErrorMaxDiagnostic'][a]={'physicalVertexIdentity':i,'dominantBone':top,'errorMM':float(e[i]*1000),'sourceTargetAuthorMagnitudeMM':float(np.linalg.norm(native_disp[i])*1000),'candidateTransferredMagnitudeMM':float(np.linalg.norm(v[i]-rest[i])*1000),'mappedTriangleSourceID':int(mapping[a+'_tri'][i])}
# Pair witness for each side diagnosis, visually marked triangles on actual native held body. Same tight hand crop and actual P/I for all arms.
newall=new['A']|new['B'];pairs=np.asarray(sorted(newall),int);vf=np.unique(pairs);cent=q['A'][F[vf]].mean(1);choose=cent[:,0]>.39;vf=vf[choose];assert len(vf)>0;pts=np.concatenate([v[F[vf].ravel()]for v in q.values()]);center=(pts.min(0)+pts.max(0))/2;span=max(np.ptp(pts,axis=0))*1.85;cam=Camera(center,span,0,75,(330,330));imgs=[]
for a,v in q.items():
    xy=cam(v);hit,ba,dep=raster(xy,F,cam.size,one_sided=False);im=Image.fromarray(clay(v,F,hit,cam));dd=ImageDraw.Draw(im)
    # actual witness triangle edges include hidden ones intentionally, no visible-only intersection proof.
    for j in vf:
        p=xy[F[j],:2];dd.line([tuple(x)for x in np.r_[p,p[:1]]],fill='#c43a35',width=2)
    imgs.append(im)
board=Image.new('RGB',(1020,410),'#e7edf0');dr=ImageDraw.Draw(board);f=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',19);s=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',15);dr.text((10,8),'Actual full Hand_M / held native finger curl: newly crossed triangle witness (red wire)',font=f,fill='#263b4d')
for j,(a,p)in enumerate(zip(q,imgs)):
    dr.text((10+j*340,40),a,fill='#263b4d',font=s);board.paste(p,(10+j*340,64))
board.save(ROOT/'results/actual-hand-contact-witness.jpg',quality=91);rec['actualWitnessBoardSHA']=sha(ROOT/'results/actual-hand-contact-witness.jpg');dump(ROOT/'results/read-only-mechanism-witness.json',rec);print(json.dumps(rec,indent=2))
