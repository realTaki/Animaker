"""Actual corrected stock screenshots and an explicitly x-ray true closed-pose physical diagnostic."""
from common import *
from evaluate import morph,canonical_gate
from PIL import ImageDraw,ImageFont
import argparse
def font(n,b=False):return ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-'+('Bold'if b else'Regular')+'.ttf',n)
def main():
 a=argparse.ArgumentParser();a.add_argument('--source',type=Path,required=True);a.add_argument('--strict-gate',type=Path,required=True);z=a.parse_args();O=D/'evaluation';r=json.loads((O/'result.json').read_text());fix=json.loads((O/'consumer-attribute-fix-result.json').read_text())
 stock=Image.open(O/'actual-stock-attribute-fix.png').convert('RGB');blink=Image.open(O/'actual-blink-attribute-fix.png').convert('RGB');W0=1990;H0=2315
 board=Image.new('RGB',(W0,H0),(22,29,40));d=ImageDraw.Draw(board);fg=(241,245,250);muted=(175,187,202);accent=(239,175,103);cyan=(116,196,216)
 def tx(x,y,s,n=24,b=False,c=fg):d.text((x,y),s,font=font(n,b),fill=c)
 tx(16,16,'Q2/e7 | Actual Willow near-eye: fixed geometry, projected paint, yaw morph',35,True);tx(16,66,'Same native physical rig + all original animations. 0 / 51.7° / 95.9° train; four held within this study. Source cameras estimated.',23,c=muted)
 frames=[0,25,35,50,65,72,80];rows={q['frame']:q for q in r['rows']};x0=196
 # six columns fit 280 each? use seven at 250 width, actual images downsample 250x312.
 tw=254;th=318;step=255
 for i,f in enumerate(frames):
  x=x0+i*step;tx(x,107,f'{f:03d} | {camera(f)["yaw"]:.0f}°',20,True,accent if rows[f]['held']else cyan);tx(x,135,'HELD'if rows[f]['held']else'TRAIN',17,c=accent if rows[f]['held']else cyan)
 y0=164
 for q,name in enumerate(['SOURCE','A · Fixed','B · Paint','C · Morph']):
  y=y0+q*352;tx(12,y+4,name,22,True);tx(12,y+37,'native A'if q==1 else 'viewer only'if q==2 else 'viewer drive'if q==3 else 'actual video',17,c=muted)
  for i,f in enumerate(frames):
   x=x0+i*step;tile=Image.open(D/('held'if rows[f]['held']else'train')/f'source-{f:03d}.png').convert('RGB')if q==0 else stock.crop((W*i,2*(q-1)*H,W*(i+1),(2*(q-1)+1)*H));board.paste(tile.resize((tw,th),Image.Resampling.LANCZOS),(x,y))
   if q>0:
    ar='ABC'[q-1];v=rows[f]['arms'][ar]['semantic']['union'];tx(x,y+321,f'contour {v["meanContourPx"]:.1f}px',19,c=muted)
 # Bottom actual blink closeup with same camera and all original blink timing.
 y=1580;d.line((12,y-6,W0-12,y-6),fill=(70,82,100),width=2);tx(15,y,'Actual native blink at +45°: visible closure is not physical validity',30,True)
 # Each 130x118 actual crop enlarged, 5 native times; three rows plus true x-ray.
 Bx=210;by=y+60;bw=168;bh=132;crop=(49,135,149,215)
 for i,t in enumerate(P['native']['blinkTimesSeconds']):tx(Bx+i*(bw+6),y+36,f'{t:.2f}s',18,True)
 for k,ar in enumerate('ABC'):
  yy=by+k*(bh+8);tx(15,yy+5,{'A':'A · Native','B':'B · Paint fade','C':'C · Yaw + blink'}[ar],20,True)
  for i,t in enumerate(P['native']['blinkTimesSeconds']):
   q=blink.crop((i*W+crop[0],2*k*H+crop[1],i*W+crop[2],2*k*H+crop[3])).resize((bw,bh),Image.Resampling.NEAREST);board.paste(q,(Bx+i*(bw+6),yy))
 # Physical X-ray from exact frozen raw source and candidate at same original native closed key, no new fit.
 j,b,_=glb(z.source,P['nativeGlbSha256']);c,d0,ch=glb(D/'candidate'/'C-yaw-native.glb');M=world(j);ns=[322,333,334,335];va=[];vc=[];ff=[];sels=[];off=0
 for n in ns:
  a0=geom(j,b,M,n);g=geom(c,d0,M,n);name=g['m']['extras']['targetNames'];dd=np.asarray([arr(c,d0,g['p']['targets'][name.index('Q2e7Yaw'+str(i))]['POSITION'])for i in range(3)]);active=np.any(dd!=0,axis=(0,2));f=g['F'];va.append(morph(a0,j,b,1.));vc.append(morph(g,c,d0,1.,45.));ff.append(f+off);sels.append(active[f].any(1));off+=len(g['P'])
 P0=np.concatenate(va);P1=np.concatenate(vc);F=np.concatenate(ff);sel=np.concatenate(sels);gate=canonical_gate(z.strict_gate);A=set(map(tuple,gate.exact(P0,F,sel).tolist()));C=set(map(tuple,gate.exact(P1,F,sel).tolist()));new=C-A;assert len(new)==63
 tri=P0[F];tri1=P1[F];na=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);nb=np.cross(tri1[:,1]-tri1[:,0],tri1[:,2]-tri1[:,0]);dots=np.sum(unit(na)*unit(nb),axis=1);bad=np.flatnonzero(sel&(dots<0));flag=np.unique(np.asarray(sorted(new)).ravel())
 cr=blink.crop((2*W+crop[0],4*H+crop[1],2*W+crop[2],4*H+crop[3])).resize((336,264),Image.Resampling.NEAREST)
 xx=Bx+5*(bw+6)+18;yy=by;board.paste(cr,(xx,yy));over=cr.copy();od=ImageDraw.Draw(over);pts=project(P1,at_yaw(45.));pts=(pts-np.array(crop[:2]))*np.array([3.36,3.3])
 for indices,col in [(flag,(255,190,30)),(bad,(255,35,75))]:
  for f in F[indices]:
   p=[tuple(map(float,p))for p in pts[f]];od.line(p+[p[0]],fill=col,width=1)
 board.paste(over,(xx+350,yy));tx(xx,yy+269,'Actual closed C',21,True);tx(xx+350,yy+269,'X-ray flagged faces',21,True);tx(xx,yy+299,'Orange = new strict-crossing faces; magenta = inverted facets (projected)',19,c=accent)
 tx(xx,yy+332,'63 new strict crossings; actual facet dot minimum −0.917.',22,True,c=accent)
 tx(xx,yy+367,'No new strict crossings in five open poses.',19,c=muted)
 yy=2057;d.rounded_rectangle((12,yy,W0-12,H0-14),radius=15,fill=(32,42,56))
 tx(27,yy+13,'Held mean projected contour error (source observed proxy, actual semantic ID)',24,True)
 for i,k in enumerate(['union','iris','dark','white']):
  x=30+i*408;tx(x,yy+52,k.upper(),19,True,c=muted)
  for a0,c0 in [('A',cyan),('B',accent),('C',(154,201,155))]:
   dy='ABC'.index(a0)*32;v=r['heldAggregate'][a0]['semantic'][k]['meanContourPx'];tx(x,yy+81+dy,f'{a0}',19,True,c0);d.rounded_rectangle((x+30,yy+85+dy,x+30+int(17*v),yy+104+dy),radius=4,fill=c0);tx(x+315,yy+81+dy,f'{v:.2f}',19,c=fg)
 tx(1690,yy+53,'Strict FAIL',25,True,c=accent);tx(1690,yy+90,'3/5 numeric',20);tx(1690,yy+119,'C plain GLB:',20);tx(1690,yy+147,'default A exact',20,c=cyan)
 tx(30,yy+192,'B closely fits 2D features but leaves a visible old-aperture seam and only fades paint. C improves projected shape 24.4% but breaks true closed blink.',22,c=fg)
 tx(30,yy+224,'Yaw driver is not part of plain GLB. B-only carrier color fix preserves all IDs and A/C pixels; dynamic artistic acceptance not established.',18,c=muted)
 board.save(O/'actual-comparison.jpg',quality=90,subsampling=0,optimize=True)
 dump(O/'defect-projection-receipt.json',dict(scope='Post-only actual X-ray projection of previously scored physical closed yaw C; no source/fit/pose change. X-ray may include occluded triangles.',newStrictPairs=len(new),affectedPairFaces=len(flag),invertedAffectedFaces=len(bad),actualCloseStockSHA256=sha(O/'actual-blink-attribute-fix.png'),boardSHA256=sha(O/'actual-comparison.jpg')))
 print('board',sha(O/'actual-comparison.jpg'),'inverted',len(bad),'strict',len(new))
if __name__=='__main__':main()
