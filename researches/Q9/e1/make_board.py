"""Post-evaluation diagnostic only. Displays actual frozen outputs, no fitting or retuning."""
import json,os
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
P=Path(__file__).resolve().parent
repo=Path(os.environ['ANIMAKER_REPO_ROOT'])
R=json.loads((P/'out/result.json').read_text())
obs=json.loads((repo/'scratch/willow/profile/hair-observed.json').read_text())
orig=Image.open(repo/'scratch/willow/inputs/views/body/full-body-four-view.png').convert('RGB').resize(tuple(obs['referenceSize']),Image.Resampling.LANCZOS)
arms=list(R['meshes']);names={'A':'A | Existing sweep','B':'B | Official NURBSSurface r179','C':'C | Official LoftGeometry r185'}
cases=list(R['meshes']['A']['rest']);angles=[0,-45,-90,180]
bg=(26,30,41);ink=(236,240,248);muted=(165,181,204);cyan=(83,210,186);gold=(245,190,106)
W=1490;im=Image.new('RGB',(W,2180),bg);d=ImageDraw.Draw(im)
def font(n,b=False):
    for f in [f'/usr/share/fonts/truetype/dejavu/DejaVuSans{"-Bold" if b else ""}.ttf',f'/usr/share/fonts/truetype/liberation/LiberationSans{"-Bold" if b else "-Regular"}.ttf',f'/usr/share/fonts/truetype/liberation2/LiberationSans{"-Bold" if b else "-Regular"}.ttf']:
        if Path(f).exists():return ImageFont.truetype(f,n)
    return ImageFont.load_default(size=n)
def t(x,y,s,n=20,col=ink,b=False):d.text((x,y),s,font=font(n,b),fill=col)
def line(y):d.line((40,y,W-40,y),fill=(58,67,85),width=2)
def tile(img,box,fill=(37,40,48)):
    x,y,w,h=box;img=img.copy();img.thumbnail((w,h),Image.Resampling.LANCZOS)
    d.rectangle((x,y,x+w,y+h),fill=fill)
    im.paste(img,(x+(w-img.width)//2,y+(h-img.height)//2))
def actual(arm,state,yaw,case=None):
    p=P/'out/actual-renders'/f'{arm}-{state}'
    if case:p/=case.replace(' ','-')
    return Image.open(p/f'{yaw:+}.png').convert('RGB')
def ref(yaw):
    return orig.crop(next(q['crop'] for q in obs['views'] if q['yaw']==yaw))
def overlay(arm,yaw):
    p=Image.open(P/'out/overlays'/f'{arm}-rest'/f'yaw{yaw:+}.png').convert('RGB')
    return p
def med(a):return float(np.median([r[a]['total_median_ms'] for r in R['timing'].values()]))
def strict(a):return sum(v['cross_outside'] for ph in ['rest','edit'] for v in R['meshes'][a][ph].values())
def selfx(a):return sum(v['self_strict_pairs'] for ph in ['rest','edit'] for v in R['meshes'][a][ph].values())
t(40,22,'Q9/e1  •  GEOMETRY OPERATORS ON WILLOW',33,ink,True)
t(40,68,'Actual work-in-progress geometry | three original selected strands | same source controls + edit',18,muted)
t(40,96,'Geometry-only clay: no iris, face paint, rig or animation. The baseline is not an accepted character.',18,gold)
line(128)
x0=356;tw=268;th=231;gap=12
for j,a in enumerate(angles):
    t(x0+j*(tw+gap),139,f'{a:+}°'+('  HELD' if a in [-45,180] else ''),20,cyan if a in [-45,180] else muted,True)
rows=[('Reference (AI-generated)',None)]+[(names[a],a)for a in arms]
for i,(label,arm) in enumerate(rows):
    y=174+i*238
    t(40,y+13,label,19,ink,True)
    if arm:
        q=R['source_contour'][arm]['rest']
        t(40,y+46,f'Whole: {q["all_mean_px"]:.3f} px',19,ink)
        t(40,y+72,f'Held: {q["held_mean_px"]:.3f} px',19,ink)
        t(40,y+98,f'Local: {q["roi_mean_px"]:.3f} px',19,ink)
        t(40,y+132,f'CPU total median: {med(arm):.2f} ms',17,muted)
        t(40,y+160,f'Outside / self (rest+edit): {strict(arm)} / {selfx(arm)}',16,muted)
        if arm!='A':
            verdict='NOT PROMOTED' if R['gates'][arm]['recommend']!='scoped_candidate' else 'SCOPED CANDIDATE'
            t(40,y+190,verdict,16,gold if verdict=='NOT PROMOTED' else cyan,True)
    else:
        t(40,y+45,'Original Willow 4-view input',18,muted)
        t(40,y+74,'Nominal yaw; not 3D truth',18,muted)
        t(40,y+103,'113 annotated contour points',18,muted)
        t(40,y+132,'10 selected visible-ROI points',18,muted)
    for j,a in enumerate(angles):
        tile(ref(a) if arm is None else actual(arm,'rest',a),(x0+j*(tw+gap),y,tw,th))
y=1135;line(y)
t(40,y+15,'FIXED HELD CONTOUR CHECK: oblique / back',23,ink,True)
t(40,y+45,'Orange: rendered outer boundary; blue: observed reference points; teal: pre-frozen selected-strand ROI. Approx. camera registration.',15,muted)
ww=178;hh=180
for i,a in enumerate(arms):
    bx=40+i*468;by=y+75
    t(bx,by,names[a],18,ink,True)
    for j,yaw in enumerate([-45,180]):
        t(bx+j*(ww+14),by+31,f'{yaw:+}°',16,muted)
        tile(overlay(a,yaw),(bx+j*(ww+14),by+55,ww,hh))
y=1450;line(y)
t(40,y+13,'SAME SEMANTIC REVISION: last 2 guide pairs narrower (×0.8) and outward',24,ink,True)
t(40,y+47,'Actual isolated meshes at frontal camera, fixed per-case framing. Left = rest. Right = edit. Other design controls unchanged.',15,muted)
cw=325;rw=165;xp=420
for j,a in enumerate(arms):t(xp+j*cw,y+82,names[a],16,cyan,True)
for i,name in enumerate(cases):
    yy=y+117+i*180;dx=R['edit']['A'][name]['tip_raw_requested_dx_m']*1e3
    t(40,yy+15,name.removesuffix(' solid'),20,ink,True)
    t(40,yy+43,f'Requested X shift: {dx:+.0f} mm',16,muted)
    for j,a in enumerate(arms):
        xx=xp+j*cw;v=R['edit'][a][name]
        tile(actual(a,'rest',0,name),(xx,yy,127,121))
        tile(actual(a,'edit',0,name),(xx+130,yy,127,121))
        t(xx,yy+125,f'Proximal RMS {v["proximal_rms_m"]*1e3:.3f} mm',14,muted)
        t(xx,yy+144,f'Tip error {v["tip_raw_abs_error_m"]*1e3:.3f} mm',14,muted)
line(2114)
t(40,2126,'Source contour is approximate and not lock-level true 3D. Runtime is local operator rebuild, not artist/agent labor.',16,muted)
t(40,2149,'All 6 ordinary GLB exports reloaded with exact positions/indices. No production rig/animation or whole-character art acceptance.',16,muted)
im.save(P/'analysis.jpg',quality=90,optimize=True,subsampling=0)
print('actual analysis.jpg',im.size,(P/'analysis.jpg').stat().st_size)
