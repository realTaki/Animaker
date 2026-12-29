import json, sys, hashlib
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import binary_erosion
from PIL import Image,ImageDraw,ImageFont
R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R))
from base.qa.posed_glb import PosedGLB
from base.qa.render_views import Camera,draw
D=Path(__file__).parent; P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));V=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_ROUND2_WORK}/candidate-v5.glb'));A=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'))
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
a=np.load(A); pre=json.load(open(A.parent/'preflight.json'));axis=pre['global_alignment']['axis']+pre['global_alignment']['rigid_x_offset_px'];top=pre['crown_common_raw_crop_y'];W,H=320,380;target=[0,1.45,0];span=.38;mag=H/span/(520/.273)
M=np.array([[mag,0,W/2-axis*mag],[0,mag,H/2-(1.61064-target[1])*H/span-top*mag]])
models={'prior':PosedGLB(P),'V5':PosedGLB(V)}
parts={k:[p for p in v.parts() if not p.name.startswith(('hair.','new-hair.'))]for k,v in models.items()}
fs=[0,45,70,90,138]; data=[]
def font(s,b=False):
 try:return ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-'+('Bold' if b else 'Regular')+'.otf',s)
 except:return ImageFont.load_default(size=s)
cw=284;ch=337;gap=4;left=19;topb=76;heads=34
board=Image.new('RGB',(left*2+cw*5+gap*4,topb+5*(ch+heads)+55),(248,248,246)); d=ImageDraw.Draw(board)
d.text((left,11),'Manju actual carrier selection: preserve the source-fitted whole silhouette, repair interfaces',font=font(30,True),fill='#1c2d35')
d.text((left,43),'Same historical approximate cameras, actual native P/I; clay uses physical triangle normals. No mesh fitting or role edits.',font=font(17),fill='#3d5158')
for i,f in enumerate(fs):
    ii=int(np.flatnonzero(a['frames']==f)[0]);yaw=float(a['yaw'][f]);C=Camera(target,span,yaw,0,(H,W))
    rgb=cv2.warpAffine(a['rgb'][ii],M,(W,H),flags=cv2.INTER_LINEAR,borderValue=(248,248,246));sm=cv2.warpAffine(a['mask'][ii].astype('uint8'),M,(W,H),flags=cv2.INTER_NEAREST).astype(bool)
    ds={k:draw(p,C,passes=('mask','clay','wire'),wire={'prior':['head/0'],'V5':['new-head.craniofacial-skin/0']}[k])for k,p in parts.items()}
    # actual image source + two outlines in one panel, physical flat clay + wire separately
    jaw=int(round(H/2-(1.61064-.273-target[1])*H/span)); row={'frame':f,'yaw':yaw}
    panel={'source':rgb}
    for k,ss in ds.items():
        m=ss['mask'];m0=m[:jaw];s0=sm[:jaw]
        row[k]={'head_roi_iou':float((m0&s0).sum()/(m0|s0).sum())}
        panel[k+'_clay']=ss['clay']
        # Actual geometric wire in same cameras, visible edges only. Source silhouette and model contour overlay.
        wire=ss['clay'].copy(); wire[ss['wire']]=[30,92,110]
        edge=m^binary_erosion(m);source_edge=sm^binary_erosion(sm)
        wire[edge]=[32,130,183];wire[source_edge]=[203,66,58]
        panel[k+'_wire']=wire
    tx=left+i*(cw+gap)
    rows=[('source',f'Source f{f} · yaw {yaw:.1f}°'),('prior_clay',f'Old shape 13,218T skin · {row["prior"]["head_roi_iou"]:.3f} IoU'),('V5_clay',f'V5 shape 1,904T skin · {row["V5"]["head_roi_iou"]:.3f} IoU'),('prior_wire','Old actual visible wire + contours'),('V5_wire','V5 actual visible wire + contours')]
    for j,(key,label) in enumerate(rows):
        yb=topb+j*(ch+heads);im=Image.fromarray(panel[key]).resize((cw,ch),Image.Resampling.LANCZOS)
        board.paste(im,(tx,yb+heads));d.rectangle((tx,yb,tx+cw,yb+heads),fill='#e1e9e6' if 'prior' in key else '#e8e8e4')
        d.text((tx+5,yb+8),label,font=font(14,True),fill='#2b4146')
    data.append(row)
d.text((left,topb+5*(ch+heads)+9),'Red = original source silhouette; blue = native contour. Old shape closer, but its eye rings are unjoined and underside intersects body; both whole art unaccepted.',font=font(17),fill='#354d52')
board.save(D/'actual-source-old-v5-clay-wire.jpg',quality=94)
(D/'sample-source-board-receipt.json').write_text(json.dumps({'scope':'Five actual historical views, fixed old source-only gauge, CPU native physical clay/visible wire and same-source mask ROI. No new fit or new independent source test. Whole material style and fine features not scored by mask.','source_sha256':sha(A),'old_sha256':sha(P),'V5_sha256':sha(V),'rows':data,'board_sha256':sha(D/'actual-source-old-v5-clay-wire.jpg')},indent=2)+'\n')
print(data)
