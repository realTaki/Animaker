"""After result source-only actual previously stored native world/pair data, no new pose or score."""
from source import *
from strict_crossing_gate import penetrating
from PIL import Image,ImageDraw,ImageFont
import math
case='native-default';owner='Shoulders and nape/0';data=J(D/'private-evaluation'/f'{case}-contacts.json');r=J(D/'native-evaluation.json');row=next(x for x in r['rows']if x['id']==case)
m=PosedGLB(SRC);z0=np.load(D/'private-source-geometry.npz')
def split(g,a):
 f=D/'private-evaluation'/f'{case}-{a}-full.npy';assert S(f)==row['actualDirectWorldRows'][a]['privateSHA256'];W=np.load(f);n=0;out={}
 for node,pi,name,p in g.surfaces():
  count=g.doc['accessors'][p['attributes']['POSITION']]['count'];out[name]=(W[n:n+count],g.triangles(name,p));n+=count
 assert n==len(W)
 return out
maps={};parts={'T':split(m,'T')}
for a in 'AB':maps[a]=np.load(D/'private-lineage'/f'{a}.npz');parts[a]=split(PosedGLB(D/'candidates'/f'{a}.glb'),a)
by=defaultdict(set)
for x,y in data['source'][owner]:by[y].add(x)
def actual_proper(A,B):
 a=A[None];b=B[None]
 return bool((penetrating(a,b)|penetrating(b,a))[0])
def interpoints(A,B):
 pts=[]
 for A0,B0 in ((A,B),(B,A)):
  e1=B0[1]-B0[0];e2=B0[2]-B0[0]
  for k in range(3):
   o=A0[k];ray=A0[(k+1)%3]-o;h=np.cross(ray,e2);det=e1@h;scale=np.linalg.norm(e1)*np.linalg.norm(ray)*np.linalg.norm(e2)
   if scale<=0 or abs(det)<=scale*1e-9:continue
   v0=o-B0[0];u=(v0@h)/det;q=np.cross(v0,e1);v=(ray@q)/det;t=(e2@q)/det
   if u>1e-5 and v>1e-5 and u+v<1-1e-5 and 1e-5<t<1-1e-5:pts.append(o+t*ray)
 return pts
unsupported={}
for a in 'AB':
 z=maps[a];sup=J(D/'private-lineage'/f'{a}.json')['perCandidateFaceOriginalSupport'];w=[]
 H0,FI=parts[a][cfg()['sourceName']];Q,G=parts[a][owner]
 for x,y in data[a][owner]:
  if by[y]&set(sup[x]):continue
  sourceid=int(z['source_face_ids'][x]);assert not by[y] and actual_proper(H0[FI[x]],Q[G[y]])
  Hp,Fp=parts['T'][cfg()['sourceName']];Qp,Gp=parts['T'][owner];assert np.array_equal(Q,Qp)and np.array_equal(G,Gp)
  assert not any(actual_proper(Hp[Fp[i]],Qp[Gp[y]])for i in sup[x])
  pts=interpoints(H0[FI[x]],Q[G[y]]);assert pts
  w.append({'actualCandidateHeadFaceID':x,'actualOriginalHeadSourceFaceID':sourceid,'actualFixedOriginalTargetOwner':owner,'actualFixedOriginalOwnerFaceID':y,'actualOriginalHeadSourceCorners':Fp[sourceid].tolist(),'actualCandidateHeadSurvivingSourceCorners':z['source_F'][x].tolist(),'actualOriginalBothFacesOfTargetHadNoSourceHeadProperCrossing':not by[y],'actualOriginalSupportFaceCount':len(sup[x]),'actualOriginalSourceSupportProperPairNone':True,'actualCandidatePairIndependentStrictTrue':True,'actualProperIntersectionWitnessWorldCoordinatesM':[v.tolist()for v in pts],'actualAllCandidateHeadVerticesOutsideProtectedRimHalo':not bool(z0['lock'][z['source_F'][x]].any())})
 unsupported[a]=w
 assert len(w)==2
assert [(z['actualCandidateHeadFaceID'],z['actualFixedOriginalOwnerFaceID'])for z in unsupported['A']]==[(z['actualCandidateHeadFaceID'],z['actualFixedOriginalOwnerFaceID'])for z in unsupported['B']]
w=unsupported['B'][0];k=w['actualCandidateHeadFaceID'];i=w['actualOriginalHeadSourceFaceID'];ys=[x['actualFixedOriginalOwnerFaceID']for x in unsupported['B']]
H0,F0=parts['T'][cfg()['sourceName']];HA,FA=parts['A'][cfg()['sourceName']];HB,FB=parts['B'][cfg()['sourceName']];P1,F1=parts['T'][owner];s0=H0[F0[i]];a0=HA[FA[k]];b0=HB[FB[k]];ctx=P1[F1[ys]]
n1=np.cross(b0[1]-b0[0],b0[2]-b0[0]);n1/=np.linalg.norm(n1);n2=np.cross(ctx[0,1]-ctx[0,0],ctx[0,2]-ctx[0,0]);n2/=np.linalg.norm(n2);d=n1+n2
if np.linalg.norm(d)<.1:d=n1-n2
d/=np.linalg.norm(d);right=np.cross(n1,n2);right/=np.linalg.norm(right);up=np.cross(d,right)
allx=np.concatenate((s0,a0,b0,ctx.reshape(-1,3)));center=allx.mean(0);extent=np.max(np.ptp((allx-center)@np.array([right,up]).T,axis=0));scale=205/extent
W,H=1110,555;im=Image.new('RGB',(W,H),'#f3f6f8');dr=ImageDraw.Draw(im);f='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';bold='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def ft(n,b=False):return ImageFont.truetype(bold if b else f,n)
def proj(x0):return (x0-center)@np.array([right,-up]).T*scale
dr.text((23,14),'Actual new neck-adjacent contact | unchanged source rim, changed neighboring facet',font=ft(27,True),fill='#173142')
dr.text((23,49),'Same actual native-default pose; true original shoulder faces 17692 / 17693 were not crossed by any source head face.',font=ft(18),fill='#173142')
for j,(a,p,ww)in enumerate((('Source original face 945',s0,[]),('A neutral QEM face 770',a0,unsupported['A']),('B shape-aware QEM face 770',b0,unsupported['B']))):
 x=25+j*362;y=113;dr.rounded_rectangle((x,y,x+338,y+335),radius=10,fill='#ffffff',outline='#d2dfe5')
 dr.text((x+8,y+4),a,font=ft(18,True),fill='#173142')
 o=np.array([x+169,y+174]);overlay=Image.new('RGBA',im.size,(0,0,0,0));draw=ImageDraw.Draw(overlay)
 for T in ctx:
  z=proj(T)+o;draw.polygon([tuple(v)for v in z],fill=(190,91,51,94),outline=(155,67,44,255),width=3)
 z=proj(p)+o;draw.polygon([tuple(v)for v in z],fill=(40,128,190,110),outline=(27,102,158,255),width=3)
 for r0 in ww:
  for V in r0['actualProperIntersectionWitnessWorldCoordinatesM']:
   x0,y0=proj(np.asarray(V))+o;draw.ellipse((x0-4,y0-4,x0+4,y0+4),fill=(198,25,49,255),outline=(255,255,255,255),width=1)
 im=Image.alpha_composite(im.convert('RGBA'),overlay).convert('RGB');dr=ImageDraw.Draw(im)
 dr.text((x+8,y+298),'Strict proper: 0'if not ww else 'Strict proper: 2 novel pairs',font=ft(18,True),fill='#9e4935'if ww else '#1e7b70')
dr.text((24,470),'Blue = actual selected original/candidate head facet; orange = fixed original shoulder triangles; red = actual proper witness.',font=ft(18),fill='#173142')
dr.text((24,499),'All candidate facet corners lie outside the locked 2-ring boundary halo. Local feature reduction creates a real new crossing.',font=ft(18),fill='#173142')
dr.text((24,526),'Perspective-free x-ray of recorded actual native triangles; no new pose, render or continuous contact claim.',font=ft(17),fill='#173142')
im.save(D/'actual-neck-contact-witness.jpg',quality=95,subsampling=0)
dump(D/'contact-witness.json',{'scope':'Post-result direct actual frozen native-default original/A/B complete world arrays and exact raw pair lists; independently recomputed proper triangle intersection witness points for both actual new pairs using same strict threshold. Source support candidate lineage explicitly checked no original contact. No pose/render or scoring change.','actualNativeEvaluationSHA256':S(D/'native-evaluation.json'),'actualSourceContactFileSHA256':S(D/'private-evaluation'/f'{case}-contacts.json'),'newUnsupportedPairs':unsupported,'actualBoardSHA256':S(D/'actual-neck-contact-witness.jpg')})
print('actual witness',S(D/'contact-witness.json'),S(D/'actual-neck-contact-witness.jpg'))
