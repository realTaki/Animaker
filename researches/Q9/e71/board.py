"""Source-only genuine existing native source samples and actual pair triangle projection; no new motion/held."""
from source import *
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
J=lambda p:json.loads(Path(p).read_text());q=J(D/'qualification.json');r=J(D/'witness-relationship.json');assert not q['qualified']
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';bold='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def T(d,p,s,n=18,b=False,c='#162b3b'):d.text(p,str(s),font=ImageFont.truetype(bold if b else font,n),fill=c)
W=1120;H=740;P0=22
a=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(a)
T(d,(P0,13),'Actual source qualification STOP: fresh endpoint already covers prior pair',31,True)
T(d,(P0,55),'Real native Finger_L_curl source motion; exact old source face IDs 476 / 10109. No linear proxy candidate.',20)
rows=r['actualNewSamples'];left=75;right=W-65;top=110;bottom=300;lo=rows[0]['actualSourceTimeSeconds'];hi=rows[-1]['actualSourceTimeSeconds']
def px(t):return left+(t-lo)/(hi-lo)*(right-left)
def py(n):return bottom-(n-23)/(40-23)*(bottom-top)
for y in (25,30,35,40):
 p=py(y);d.line((left,p,right,p),fill='#d9dee5');T(d,(P0,p-11),str(y),15)
ps=[(px(x['actualSourceTimeSeconds']),py(x['actualSourceProperStrictPairCount']))for x in rows];d.line(ps,fill='#5e8098',width=3)
for x,p in zip(rows,ps):
 c='#c13f45'if x['knownPriorPairPresentInThisActualNewSample']else '#24658d'
 rr=7 if x['isActualNewEndpoint']else 5;d.ellipse((p[0]-rr,p[1]-rr,p[0]+rr,p[1]+rr),fill=c)
 T(d,(p[0]-21,bottom+12),f"{x['actualSourceTimeSeconds']:.4f}",12)
old=r['actualPriorTimeSeconds'];x=px(old);d.line((x,top,x,bottom),fill='#b47c23',width=2);T(d,(x-75,top-26),'Prior e44 .90625 s',15,True)
T(d,(left,bottom+35),'Actual sampled strict pair count; red = old known pair present. Fresh last endpoint includes the known pair.',18,True)
# X-ray actual original face geometry from already saved source sample pairs, no rerender of native pose.
F=np.load(PATHS['lineage'])['physical_source_F'];assert digest(F.astype('<i8'))==q['actualStableOriginalPhysicalFaceRosterSHA256'];pair=r['actualSameOriginalPhysicalFacePairIDs'];f=F[pair]
ts=[rows[5],rows[-1]];PP=[]
for x in ts:
 t=x['actualSourceTimeSeconds'];p=D/'private-development'/f't{int(round(t*800000)):07}.npz';assert S(p)==x['privateSourcePoseSHA256'];PP.append(np.load(p)['P'])
# Same view orientation from source actual triangle endpoint geometry only; panel centers local,
# source-native scale held constant, x-ray no visibility claim.
norm=np.cross(PP[-1][f[0,1]]-PP[-1][f[0,0]],PP[-1][f[0,2]]-PP[-1][f[0,0]]);norm/=np.linalg.norm(norm);e=PP[-1][f[0,1]]-PP[-1][f[0,0]];e/=np.linalg.norm(e);up=np.cross(norm,e);n=320
pp=[np.column_stack((p@e,-p@up)) for p in PP];cent=[v[f].reshape(-1,2).mean(0)for v in pp];span=max(np.ptp(v[f].reshape(-1,2),axis=0).max()for v in pp)*1.4;scale=(n-40)/span
for j,(v,ct,row,p)in enumerate(zip(pp,cent,ts,PP)):
 x0=P0+160+j*506;y0=390;T(d,(x0,y0-30),f"{row['actualSourceTimeSeconds']:.5f} s | "+('strict pair present'if row['knownPriorPairPresentInThisActualNewSample']else 'strict pair absent'),20,True)
 xy=(v-ct)*scale+n/2;im=Image.new('RGB',(n,n),'#eef1f4');dd=ImageDraw.Draw(im,'RGBA')
 # actual adjacent original triangles in the same native source, xray context, not source visibility claims.
 near=np.flatnonzero(np.isin(F,np.unique(f)).any(1))
 for k in near:
  tv=[tuple(p0)for p0 in xy[F[k]]];dd.line(tv+[tv[0]],fill=(100,125,143,105),width=1)
 for k,col in zip(f,((213,72,63,80),(27,131,178,80))):
  tv=[tuple(p0)for p0 in xy[k]];dd.polygon(tv,fill=col);dd.line(tv+[tv[0]],fill=col[:3]+(255,),width=3)
 a.paste(im,(x0,y0));T(d,(x0,y0+n+6),'Actual source triangle pair x-ray; not swept proof.',14)
a.save(D/'actual-source-sweep-stop-board.jpg',quality=95,subsampling=0)
