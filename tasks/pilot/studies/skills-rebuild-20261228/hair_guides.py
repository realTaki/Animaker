"""Fresh original author controls: tapered crescent crown/fringe and longer side/rear pieces."""
import json, math
from pathlib import Path
import numpy as np
D=Path(__file__).parent
G=[]
def add(name,coords,widths,normal,col,inner=False,samples=17):
 # Profile is [arc fraction, half width cm, crescent thickness cm].
 G.append({'name':name,'points':coords,'profile':widths,'normal':normal,'color':col,'inner':inner,'samples':samples})
# Crown and rear flow: each independently shaped from crest/nape to actual waist-level tapered tips.
# Start on different crown sectors, overlap neighboring rails; avoid a single full-scalp cap.
for j,deg in enumerate([76,104,132,159,181,204,230,257,284]):
 a=math.radians(deg);s=math.sin(a);c=math.cos(a)
 root=[.020*s,1.681-.004*abs(s),.009+.024*c]
 p1=[.066*s,1.653-.006*abs(s),.009+.078*c]
 p2=[.099*s,1.554,.006+.116*c]
 p3=[.101*s,1.432,-.029+.110*c]
 if j in (0,8):
  p2=[.102*s,1.564,.039]
  p3=[.107*s,1.432,-.061]
 p4=[.116*s,1.300,-.074+.089*c]
 p5=[.119*s,1.175,-.104+.068*c]
 if j%2==0:
  p1[0]+=.004*s;p1[2]+=.004*c
  p2[0]+=.007*s;p2[2]+=.007*c
  p3[0]+=.006*s;p3[2]+=.006*c
  p4[0]+=.004*s;p4[2]+=.004*c
 end=[.108*s+(.010 if j%2 else -.007),1.045+(.039*abs(s)+.017*(j%3)), -.127+.038*c]
 col=['#202c43','#233048','#1e293e','#25334c','#202b41','#223148','#1c283d','#253249','#212e46'][j]
 path=[root,p1,p2,p3,p4,p5,end] if j not in (0,8) else [root,p1,p2,[.107*s,1.532,.022],[.104*s,1.493,-.038],p3,p4,p5,end]
 add(f'Rear crown lock {j+1:02}',path,
     [[0,.008,.002],[.12,.029,.005],[.33,.037,.006],[.56,.037,.005],[.80,.027,.005],[.92,.013,.003],[1,0,0]], [s,.55,c],col,samples=20)
# Inner long nape blue strands peek out through the individual dark outer layers.
for side in [-1,1]:
 for k in range(2):
  x=side*(.062+.019*k)
  pts=[[side*(.086+.011*k),1.506,-.052],[side*(.089+.015*k),1.451,-.035],[x+side*.016,1.411,-.020],[x+side*.013,1.275,-.044],[x+side*.012,1.171,-.071],[x+side*.013,1.106+.022*k,-.105]]
  add(f'Blue nape underlayer {side:+} {k}',pts,[[0,.009,.003],[.18,.022,.005],[.50,.025,.008],[.8,.023,.006],[.94,.012,.003],[1,0,0]],[side*.65,.2,-.75], '#345b9e',True,16)
# Long temple/face framing strands. Outer locks sit just outside ear/cheek; inner accent visible behind.
for side in [-1,1]:
 for k in range(2):
  root=[side*(.018+.015*k),1.678-.002*k,.031+.009*k]
  pts=[root,[side*(.063+.006*k),1.647,.076-.011*k],[side*(.088-.001*k),1.554,.097-.014*k],[side*(.095+.001*k),1.452,.094-.023*k],[side*(.102+.004*k),1.350,.073-.028*k],[side*(.096+.009*k),1.238+.047*k,.074-.028*k]]
  add(f'Temple curtain {side:+} {k}',pts,[[0,.008,.002],[.16,.022,.005],[.44,.014,.004],[.75,.018,.004],[.92,.010,.003],[1,0,0]],[side*.65,.4,.7],['#202b40','#26354f'][k],samples=18)
# Individually directed tapered asymmetric fringe lobes. Roots spread around a slight left part.
# Crown-to-forehead paths reach eye-top only in the centre; side tips are shorter.
for j,(rx,tx,ty,tz) in enumerate([
 (-.024,-.083,1.556,.080),(-.015,-.063,1.555,.104),(-.010,-.032,1.542,.117),
 (-.004,.002,1.533,.122),(.010,.026,1.545,.117),(.023,.050,1.551,.105),(.036,.076,1.560,.086)
]):
 pts=[[rx,1.678-.003*abs(rx/.04),.039],[rx*.72+tx*.28,1.666-.005*abs(tx/.09),.075],[rx*.30+tx*.70,1.620,.111-.025*(abs(tx)/.09)+(.004 if j%2 else -.001)],[tx*.94,1.578,.113-.024*(abs(tx)/.09)],[tx,ty,tz]]
 add(f'Fringe {j+1:02}',pts,[[0,.007,.002],[.18,.020,.004],[.52,.021,.005],[.82,.011,.003],[.94,.005,.0018],[1,0,0]],[0,.65,.77],['#26364f','#1e2b42','#26364f','#1e293f','#22314a','#26374f','#202e45'][j],samples=14)
(D/'hair-guides.json').write_text(json.dumps(G,indent=2)+'\n')
