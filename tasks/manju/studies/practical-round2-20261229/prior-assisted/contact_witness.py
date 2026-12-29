"""Actual new ear/hair contact pair; independent exact predicate on frozen native geometry, no fitting."""
from anatomical_fit import *
from strict_crossing_gate import cross_exact
from posed_glb import Part
from PIL import Image,ImageDraw,ImageFont
c=PosedGLB(D/'candidate-prior-assisted.glb');a=PosedGLB(INPUT);names=['new-head.ear.R/0','new-hair.pink.left-side/0'];qa0=json.loads((B/'candidate-v5-qa.json').read_text());qa1=json.loads((D/'candidate-qa.json').read_text())
def get(m):
 pp={p.name:p for p in m.parts()};r=[];srf={n:(n0,pr)for n0,_,n,pr in m.surfaces()}
 for k in names:
  x=pp[k];n0,pr=srf[k];mapping=m.doc['meshes'][m.doc['nodes'][n0]['mesh']].get('extras',{}).get('physicalVertexMap')
  if mapping is None:
   P,ii=np.unique(x.points,axis=0,return_inverse=True);ii=ii.reshape(-1)
  else:
   ii=np.asarray(mapping,int);P=np.zeros((ii.max()+1,3));P[ii]=x.points;assert np.max(abs(P[ii]-x.points))<1e-8
  r.append((P,ii[x.triangles]))
 return r
P0,F0=get(a)[0];Q0,G0=get(a)[1];P1,F1=get(c)[0];Q1,G1=get(c)[1];p0=cross_exact(P0,F0,Q0,G0);p1=cross_exact(P1,F1,Q1,G1);assert len(p0)==0 and len(p1)==49;assert np.array_equal(Q0,Q1)and np.array_equal(G0,G1)
record=next(v for v in qa1['restCrossings']['head×hair']if [v['A'],v['B']]==names);assert {tuple(x)for x in p1}=={tuple(x)for x in record['pairs']}
w=(P1[F1[p1[:,0]]].mean(1)+Q1[G1[p1[:,1]]].mean(1))/2
out=Image.open(D/'body-bust.png').convert('RGB');W,H=310,390;board=Image.new('RGB',(W*4,H*2+70),'white');d=ImageDraw.Draw(board);font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',16);d.text((8,7),'49 new actual strict pairs: R ear × left pink lock; prior 0 | projected face-center proxies (not visibility)',font=font,fill='#18202b')
rows=[]
for j,yaw in enumerate((0,45,90,180)):
 for k in [0,1]:board.paste(out.crop((j*W,k*H,(j+1)*W,(k+1)*H)),(j*W,34+k*H))
 cam=Camera([0,1.36,0],.72,yaw,0,(H,W));xy=cam(w)[:,:2]
 for x,y in xy:d.ellipse((j*W+x-2,34+H+y-2,j*W+x+2,34+H+y+2),fill='#f43b49')
 d.text((j*W+3,34+H*2+5),f'V5 upper / candidate lower | yaw {yaw}',font=font,fill='#18202b');rows.append({'yaw':yaw,'projectedProxyBoundsPx':[xy.min(0).tolist(),xy.max(0).tolist()]})
board.save(D/'new-contact-witness.jpg',quality=93)
res={'actualInputSHA256':sha(INPUT),'actualCandidateSHA256':sha(D/'candidate-prior-assisted.glb'),'namedPair':names,'baselineStrict':len(p0),'candidateStrict':len(p1),'actualStrictFaceIDPairs':p1.tolist(),'actualWitnessFaceCenterAverageBoundsM':[w.min(0).tolist(),w.max(0).tolist()],'hairRawPhysicalP_IExact':True,'matchesOverallFrozenQAPairs':True,'actualBoardSHA256':sha(D/'new-contact-witness.jpg'),'projectionScope':'Actual triangle median-center average proxies, NOT exact intersection points, not visibility test. Red marks can be occluded by hair. Source metric unaffected.','projected':rows}
(D/'contact-witness.json').write_text(json.dumps(res,indent=2)+'\n');print('exact added strict 49, witness bounds',res['actualWitnessFaceCenterAverageBoundsM'],sha(D/'contact-witness.json'))
