"""Source-only neutral native nail/hand inventory; no target Vertices requested, no fit."""
from pathlib import Path
import sys,collections,json,resource,time
D=Path(__file__).resolve().parent;R=D.parents[1];sys.path.insert(0,str(R))
from native_body import *
D=Path(__file__).resolve().parent
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import ImageDraw,ImageFont
s=time.monotonic();g=load(raw(),False);assert not g['truth']
P,F=g['P'],g['T'];W=g['nativeWeights'];f=FBX(raw());ob={x.props[0]:x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};inc=collections.defaultdict(list)
for x in f.tree('Connections').kids:
 if x.name=='C'and len(x.props)>=3 and all(isinstance(z,int) for z in x.props[1:3]):inc[x.props[2]].append(x.props[1])
def kids(i,n,sub=None):return [ob[j]for j in inc[i]if j in ob and ob[j].name==n and(sub is None or text(ob[j].props[2])==sub)]
m=next(x for x in ob.values()if x.name=='Model'and text(x.props[1])=='SiroinoSotai_PC');gm=kids(m.props[0],'Geometry','Mesh')[0];p=polies(gm.value('PolygonVertexIndex'));MM=gm.first('LayerElementMaterial').value('Materials');mats=[text(x.props[1])for x in kids(m.props[0],'Material')];MM=np.repeat(MM,len(p))if len(MM)==1 else MM;TM=np.repeat(MM,[len(x)-2 for x in p]);assert len(TM)==len(F)
def ccs(P,F,weld):
 if weld:q,iv=np.unique(P,axis=0,return_inverse=True);T=iv[F]
 else:q=P;iv=np.arange(len(P));T=F
 E=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]);n,l=connected_components(coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(len(q),len(q))),directed=False);l=l[iv]
 r=[]
 for k in range(n):
  jj=np.flatnonzero(l==k);ff=np.flatnonzero(np.all(l[F]==k,axis=1))
  if len(ff)==0:continue
  pp=P[jj];r.append({'component':int(k),'V':int(len(jj)),'T':int(len(ff)),'pmin':pp.min(0).tolist(),'pmax':pp.max(0).tolist(),'center':pp.mean(0).tolist(),'materialCounts':{mats[int(a)]:int((TM[ff]==a).sum())for a in np.unique(TM[ff])}})
 return l,r
lr,cr=ccs(P,F,False);lw,cw=ccs(P,F,True)
print('source neutral original mesh materials',mats,[(mats[int(a)],int((TM==a).sum()))for a in np.unique(TM)])
print('raw component count',len(cr),'welded',len(cw))
for a in cr:
 if a['pmax'][0]>.45 and a['T']<2000:print('positive hand native raw',a)
for a in cw:
 if a['pmax'][0]>.45 and a['T']<2000:print('positive hand native welded',a)
keys={k:[]for k in ['Nail_Off','Nail_Off_M','Nail_Round_UV1','Nail_Square_UV2','Nail_LongAlmond_UV3']}
# Index metadata only; explicitly do not get selected target Vertices.
for b in kids(gm.props[0],'Deformer','BlendShape'):
 for c in kids(b.props[0],'Deformer','BlendShapeChannel'):
  k=text(c.props[1])
  if k not in keys:continue
  a=kids(c.props[0],'Geometry','Shape')[0].value('Indexes')
  keys[k]=[{'rawComponent':int(x),'sourceSparseIndexCount':int((lr[a]==x).sum())}for x in np.unique(lr[a])]
print('actual native key index metadata grouped',keys)
# Neutral full visible hand, all original mesh context; separate native material ownership diagnostic.
CENTER=(.56,1.115,.02);SPAN=.21;N=700
ims=[]
for y,p in [(0,90),(0,0),(90,0),(35,40),(-35,40),(-90,0)]:
 C=Camera(CENTER,SPAN,y,p,(N,N));h,_,d=raster(C(P),F,C.size,one_sided=False);im=clay(P,F,h,C);Image.fromarray(im).save(D/f'actual-neutral-hand-{y}-{p}.png');ims.append((im,y,p))
 vals={mats[int(a)]:int(((h>=0)&(TM[np.maximum(h,0)]==a)).sum())for a in np.unique(TM)};print('actual neutral hand winner materials',y,p,vals)
board=Image.new('RGB',(1200,822),'white');draw=ImageDraw.Draw(board)
for i,(im,y,p) in enumerate(ims):
 x=i%3*400;z=i//3*411;board.paste(Image.fromarray(im).resize((390,390)),(x,z+20));draw.text((x+5,z+4),f'{y},{p}',fill='black')
board.save(D/'actual-neutral-hand-board.jpg',quality=92)
out={'sourceFBXSHA':sha(raw()),'sourceNeutralOnly':True,'actualAuthorNativeVT':[len(P),len(F)],'actualMaterials':mats,'actualRawComponents':cr,'actualWeldedComponents':cw,'actualNativeNailKeyIndexMetadataOnly':keys,'actualBoardSHA':hf(D/'actual-neutral-hand-board.jpg'),'elapsedS':time.monotonic()-s,'peakRSSKiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'scope':'Only original neutral positions/topology/material/native sparse Index metadata; no selected original target field values or candidate.'}
wr(D/'scout.json',out);print('receipt',hf(D/'scout.json'))
