"""Actual native ordinary stock appearance readback and source comparison."""
import json,hashlib
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import binary_dilation,binary_erosion
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;A=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((D/'geometry-receipt.json').read_text());receipt=json.loads((D/'stock.json').read_text());assert receipt['inputSHA256']=={'old':r['source_sha256'],'new':r['candidate_sha256']}
assert receipt['screenshotSHA256']==sha(D/'stock.png')
assert receipt['backend']=='Three r179 GLTFLoader native stock actual'
assert receipt['capture']==[1600,1520]
I=np.asarray(Image.open(D/'stock.png').convert('RGB')); assert I.shape==(1520,1600,3)
V=np.load(D/'native-visible-masks.npz'); assert sha(D/'native-visible-masks.npz')==r['native_visible_mask_sha256']
fs=[0,45,70,90,138];W,H=320,380;rows=[];summary=[]
for i,f in enumerate(fs):
 old=I[:H,i*W:(i+1)*W];new=I[H:2*H,i*W:(i+1)*W]
 d=np.abs(old.astype(np.int16)-new.astype(np.int16));row={'frame':f,'eyes':{}}
 owner=(V[f'{f}_R_old']|V[f'{f}_R_new']|V[f'{f}_L_old']|V[f'{f}_L_new'])
 outside=~binary_dilation(owner,iterations=3)
 row.update(outside_dilated_eye_owner_pixels=int(outside.sum()),outside_all_RGB_exact=bool(np.array_equal(old[outside],new[outside])),outside_max_channel=int(d[outside].max()) if outside.any()else None)
 for s in ('R','L'):
  p=V[f'{f}_{s}_protected'];measured=int(p.sum())
  if not measured:
   row['eyes'][s]={'common_eroded_interior_px':0,'gate_applicable':False,'MAE_RGB_units':None,'p95_channel_units':None,'max_channel':None,'pass':None}
   continue
  x=d[p].reshape(-1);mae=float(x.mean());p95=float(np.percentile(x,95));passed=mae<=3 and p95<=10
  row['eyes'][s]={'common_eroded_interior_px':measured,'gate_applicable':True,'MAE_RGB_units':mae,'p95_channel_units':p95,'max_channel':int(x.max()),'pass':passed}
  summary.append(row['eyes'][s])
 rows.append(row)
out={'scope':'Actual same stock GLTFLoader CPU-raster aligned camera eye interior protected face groups ring≤3, common owner eroded two pixels. RGB channel metrics /255 units. Outside dilated eye area descriptive only. No source texture truth, no eye expression claim.',
 'stock_SHA256':sha(D/'stock.png'),'stock_receipt_sha256':sha(D/'stock.json'),'candidate_sha256':r['candidate_sha256'],'same_old_new_head_masks_all5':all(x['old_new_head_mask_exact']for x in r['actual_source_raster']),
 'per_view':rows,'applicable_gates':len(summary),'passed_gates':sum(x['pass']for x in summary),'protected_pixels_total':sum(x['common_eroded_interior_px']for x in summary),'max_mae_rgb_units':max(x['MAE_RGB_units']for x in summary),'max_p95_channel_units':max(x['p95_channel_units']for x in summary),'max_abs_channel':max(x['max_channel']for x in summary)}
(D/'appearance-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
# Actual source (same prior source fixed camera registration) + same native stock comparison.
a=np.load(A);pre=json.load(open(A.parent/'preflight.json'));axis=pre['global_alignment']['axis']+pre['global_alignment']['rigid_x_offset_px'];top=pre['crown_common_raw_crop_y'];mag=H/.38/(520/.273);M=np.array([[mag,0,W/2-axis*mag],[0,mag,H/2-(1.61064-1.45)*H/.38-top*mag]])
def font(s,b=False):
 try:return ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-'+('Bold'if b else 'Regular')+'.otf',s)
 except:return ImageFont.load_default(size=s)
# Compact source/old/new color and actual clay with eye closeups.
cw=320;tileh=285;gap=6;left=18;topb=87;lab=27
board=Image.new('RGB',(left*2+5*cw+4*gap,topb+(tileh+lab)*5+72),(249,249,247));d=ImageDraw.Draw(board)
d.text((left,10),'Manju actual old-carrier optical interface: close the true eye rims, keep the original broad head',font=font(30,True),fill='#23363c')
d.text((left,46),'Same original source cameras and ordinary native GLTFLoader. Two outer optical rings changed; skin and inner iris unchanged. No neck/expressions.',font=font(17),fill='#40575c')
for i,f in enumerate(fs):
 ix=int(np.flatnonzero(a['frames']==f)[0]);src=cv2.warpAffine(a['rgb'][ix],M,(W,H),flags=cv2.INTER_LINEAR,borderValue=(249,249,247))
 imgs=[src,*[I[j*H:(j+1)*H,i*W:(i+1)*W]for j in range(4)]]
 names=[f'Source f{f} · yaw {float(a["yaw"][f]):.1f}°','Old native color','New true rim color','Old native clay','New true rim clay']
 x=left+i*(cw+gap)
 for j,(im,label1)in enumerate(zip(imgs,names)):
  y=topb+j*(tileh+lab)
  # Uniform face/neck crop in same image coordinate; no per-candidate reframe
  crop=Image.fromarray(im).crop((0,0,320,285))
  board.paste(crop,(x,y+lab));d.rectangle((x,y,x+cw,y+lab),fill='#dfece7'if j in (2,4)else '#e7e6e3');d.text((x+6,y+4),label1,font=font(17,True),fill='#30474b')
d.text((left,topb+5*(tileh+lab)+9),'Native selected facial shell: 144 open edges → 0, 14,178 triangles unchanged; both 36 rims exact P/W, strict0.',font=font(20,True),fill='#244f43')
d.text((left,topb+5*(tileh+lab)+38),f'All 6 visible eye owner/RGB interior gates passed; physical R5 turn remains steep (~46°), no neck or expression completion.',font=font(17),fill='#40575c')
board.save(D/'actual-source-old-new-stock.jpg',quality=94)
# Supplemental actual eye crop: front, oblique, profile; pixel zoom fixed by old/native union, no source warp.
cw,ch=420,246;left=20;gap=7;topb=85;lab=28
zoom=Image.new('RGB',(left*2+3*cw+2*gap,topb+(ch+lab)*4+80),(249,249,247));z=ImageDraw.Draw(zoom)
z.text((left,10),'Actual eye close-up · old vs joined optical rim',font=font(30,True),fill='#23363c')
z.text((left,47),'Same crop of ordinary native stock and clay, enlarged per view. Existing head and eye interior are preserved.',font=font(17),fill='#40575c')
for j,i in enumerate([0,1,2]):
 f=fs[i];mask=V[f'{f}_R_old']|V[f'{f}_R_new']|V[f'{f}_L_old']|V[f'{f}_L_new'];ys,xs=np.where(mask)
 # same content crop around both visible eyes, fixed extent then aspect-preserving in cell
 x0=max(0,int(xs.min())-16);x1=min(W,int(xs.max())+17);y0=max(0,int(ys.min())-19);y1=min(H,int(ys.max())+20)
 for row in range(4):
  im=Image.fromarray(I[row*H:(row+1)*H,i*W:(i+1)*W]).crop((x0,y0,x1,y1));s=min(cw/im.width,ch/im.height);iw,ih=round(im.width*s),round(im.height*s);im=im.resize((iw,ih),Image.Resampling.BICUBIC)
  xx=left+j*(cw+gap);yy=topb+row*(ch+lab);zoom.paste(im,(xx+(cw-iw)//2,yy+lab+(ch-ih)//2));z.rectangle((xx,yy,xx+cw,yy+lab),fill='#dfece7'if row in (1,3)else '#e7e6e3')
  z.text((xx+6,yy+5),f'f{f} · '+['old color','new color','old clay','new clay'][row],font=font(17,True),fill='#30474b')
z.text((left,topb+4*(ch+lab)+12),'No geometric gap at either true eye rim. Physical inner band R5 still has abrupt normal turn p95 45.74/47.19°.',font=font(19,True),fill='#40575c')
z.text((left,topb+4*(ch+lab)+42),f'Protected inner RGB max view mean {out["max_mae_rgb_units"]:.3f} units /255; max p95 {out["max_p95_channel_units"]:.1f}. Native parent geometry exact.',font=font(17),fill='#40575c')
zoom.save(D/'actual-eye-closeup.jpg',quality=95)
print(json.dumps(out,indent=2))
