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
B=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_OPTICAL_BRIDGE_WORK}'))
b=json.loads((B/'geometry-receipt.json').read_text());bc=json.loads((B/'stock.json').read_text())
assert bc['inputSHA256']['new']==b['candidate_sha256'];assert bc['screenshotSHA256']==sha(B/'stock.png')
J=np.asarray(Image.open(B/'stock.png').convert('RGB'));assert J.shape==I.shape
assert np.array_equal(I[:H],J[:H]) and np.array_equal(I[2*H:3*H],J[2*H:3*H])
C=np.load(B/'native-visible-masks.npz');assert sha(B/'native-visible-masks.npz')==b['native_visible_mask_sha256']
summary2=[]
for i,f in enumerate(fs):
 row={'frame':f,'eyes':{}}
 for s in ('R','L'):
  p=C[f'{f}_{s}_new'];q=V[f'{f}_{s}_new'];joint=p|q
  row['eyes'][s]={'closure_tangent_owner_iou':float((p&q).sum()/joint.sum()) if joint.any()else None,'closure_visible_px':int(p.sum()),'tangent_visible_px':int(q.sum())}
 row['changed_color_pixels_closure_tangent']=int(np.any(J[H:2*H,i*W:(i+1)*W]!=I[H:2*H,i*W:(i+1)*W],axis=2).sum())
 summary2.append(row)
br=json.loads((D/'build-receipt.json').read_text())
gates={
  'both_R5_p95_20pct_reduction':all(r['eyes'][s]['physical_dihedral_new']['ring5_shared_outer_transition']['dihedral_deg_p50_p95_max'][1]<=.8*b['eyes'][s]['physical_dihedral_new']['ring5_shared_outer_transition']['dihedral_deg_p50_p95_max'][1] for s in ('R','L')),
  'both_R4_p95_nonregressive':all(r['eyes'][s]['physical_dihedral_new']['ring4_shared_inner_transition']['dihedral_deg_p50_p95_max'][1]<=1e-6+b['eyes'][s]['physical_dihedral_new']['ring4_shared_inner_transition']['dihedral_deg_p50_p95_max'][1] for s in ('R','L')),
  'physical_closure_same_and_all_strict0':r['selected_head_shell_physical_new']==b['selected_head_shell_physical_new'] and all(r['eyes'][s]['head_eye_cross_new']==0 and r['eyes'][s]['single_eye_weld_after']['strict_pairs']==0 for s in ('R','L')),
  'only_R5_P_and_adjacent_N_exact_native_closure_seam':all(br['eyes'][s]['all_non_R5_raw_P_exact'] and br['eyes'][s]['min_facet_dot_vs_closure']>0 and br['eyes'][s]['min_facet_dot_vs_old']>0 and br['eyes'][s]['old_chart_sign_flips']==0 and all(r['eyes'][s]['raw_rim_tuple_exact'].values()) and r['eyes'][s]['physical_seam']['opposite_directed']==36 for s in ('R','L')),
  'native_8_pose_gaps0':len(r['native_poses'])==8 and all(x['exact_shared_world'] and x['nonoptic_pose_P_I_exact'] for x in r['native_poses']),
  'native_old_head_masks_and_all_owner_gates':out['same_old_new_head_masks_all5'] and all(e['mask_gate_pass'] for z in r['actual_source_raster'] for e in z['eyes'].values() if e['gate_applicable']),
  'native_protected_RGB_all_pass':out['applicable_gates']>=1 and out['passed_gates']==out['applicable_gates']
}
rr={'scope':'One practical old native optical band closure refinement; no source shape fitting, no expression or promotion. Quantitative gates only; board visual separately reviewed.','old_sha256':r['source_sha256'],'closure_sha256':b['candidate_sha256'],'candidate_sha256':r['candidate_sha256'],'native_old_stock_and_clay_rows_byte_exact_to_prior_capture':True,'gates':gates,'gate_count':len(gates),'pass_count':sum(gates.values()),'closure_vs_tangent_rows':summary2,'closure_stock_sha256':sha(B/'stock.png'),'tangent_stock_sha256':sha(D/'stock.png')}
(D/'comparison-receipt.json').write_text(json.dumps(rr,indent=2)+'\n')
print(json.dumps(rr,indent=2))
# Compact actual zoom board, same crop all three variants. Source first row.
a=np.load(A);pre=json.load(open(A.parent/'preflight.json'));axis=pre['global_alignment']['axis']+pre['global_alignment']['rigid_x_offset_px'];top=pre['crown_common_raw_crop_y'];mag=H/.38/(520/.273);M=np.array([[mag,0,W/2-axis*mag],[0,mag,H/2-(1.61064-1.45)*H/.38-top*mag]])
def font(s,b=False):
 try:return ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-'+('Bold'if b else 'Regular')+'.otf',s)
 except:return ImageFont.load_default(size=s)
cw,ch=390,202;left=20;gap=8;tb=83;lab=26
zoom=Image.new('RGB',(left*2+4*cw+3*gap,tb+(ch+lab)*7+92),(249,249,247));z=ImageDraw.Draw(zoom)
z.text((left,9),'Manju native optical band · exact rim closure then tangent refinement',font=font(30,True),fill='#23363c')
z.text((left,45),'Same fixed source registration and native camera; old / first real closure / new R5 only. No head shape or eyelid paint edit.',font=font(18),fill='#40575c')
for j,i in enumerate([0,1,2,3]):
 f=fs[i]
 mask=V[f'{f}_R_old']|V[f'{f}_R_new']|V[f'{f}_L_old']|V[f'{f}_L_new']|C[f'{f}_R_new']|C[f'{f}_L_new'];ys,xs=np.where(mask)
 x0=max(0,int(xs.min())-17);x1=min(W,int(xs.max())+18);y0=max(0,int(ys.min())-17);y1=min(H,int(ys.max())+18)
 ix=int(np.flatnonzero(a['frames']==f)[0]);src=cv2.warpAffine(a['rgb'][ix],M,(W,H),flags=cv2.INTER_LINEAR,borderValue=(249,249,247))
 ims=[src,I[:H,i*W:(i+1)*W],J[H:2*H,i*W:(i+1)*W],I[H:2*H,i*W:(i+1)*W],I[2*H:3*H,i*W:(i+1)*W],J[3*H:,i*W:(i+1)*W],I[3*H:,i*W:(i+1)*W]]
 labels=[f'Source f{f} yaw {float(a["yaw"][f]):.0f}°','Old color','First closure color','Tangent R5 color','Old clay','First closure clay','Tangent R5 clay']
 for row,(raw,label) in enumerate(zip(ims,labels)):
  im=Image.fromarray(raw).crop((x0,y0,x1,y1));scale=min(cw/im.width,ch/im.height);iw,ih=round(im.width*scale),round(im.height*scale);im=im.resize((iw,ih),Image.Resampling.BICUBIC)
  xx=left+j*(cw+gap);yy=tb+row*(ch+lab);zoom.paste(im,(xx+(cw-iw)//2,yy+lab+(ch-ih)//2));z.rectangle((xx,yy,xx+cw,yy+lab),fill='#dfece7'if row in (3,6)else '#e7e6e3')
  z.text((xx+6,yy+3),label,font=font(17,True),fill='#30474b')
z.text((left,tb+7*(ch+lab)+9),'Real R5 physical p95 turn 45.74→6.91° / 47.19→4.77°. 36+36 rim positions and skin weights exact; selected skin/optic/mouth strict0.',font=font(19,True),fill='#244f43')
z.text((left,tb+7*(ch+lab)+40),'Existing iris and original clay head kept, strong skin/optic boundary crease remains. This does not create native face expressions or correct the neck.',font=font(17),fill='#40575c')
zoom.save(D/'actual-three-way-eye-comparison.jpg',quality=94)
# Whole same five-view source board, 7 rows and no per-candidate crop.
cw,ch=320,283;left=16;gap=6;tb=78;lab=25
board=Image.new('RGB',(left*2+5*cw+4*gap,tb+(ch+lab)*7+75),(249,249,247));d=ImageDraw.Draw(board)
d.text((left,8),'Actual prior Manju · old, true optical closure and tangent-refined optical rim',font=font(30,True),fill='#23363c')
d.text((left,44),'Three genuine ordinary native GLTFLoader outputs, same 5 approximate source views. Same original 51,630T whole model.',font=font(17),fill='#40575c')
for i,f in enumerate(fs):
 ix=int(np.flatnonzero(a['frames']==f)[0]);src=cv2.warpAffine(a['rgb'][ix],M,(W,H),flags=cv2.INTER_LINEAR,borderValue=(249,249,247))
 ims=[src,I[:H,i*W:(i+1)*W],J[H:2*H,i*W:(i+1)*W],I[H:2*H,i*W:(i+1)*W],I[2*H:3*H,i*W:(i+1)*W],J[3*H:,i*W:(i+1)*W],I[3*H:,i*W:(i+1)*W]]
 labels=[f'Source f{f} yaw {float(a["yaw"][f]):.0f}°','Old color','First closure color','Tangent color','Old clay','First closure clay','Tangent clay']
 for row,(raw,label) in enumerate(zip(ims,labels)):
  xx=left+i*(cw+gap);yy=tb+row*(ch+lab);board.paste(Image.fromarray(raw).crop((0,0,cw,ch)),(xx,yy+lab));d.rectangle((xx,yy,xx+cw,yy+lab),fill='#dfece7'if row in (3,6)else '#e7e6e3')
  d.text((xx+6,yy+3),label,font=font(17,True),fill='#30474b')
d.text((left,tb+7*(ch+lab)+9),f'Numeric {rr["pass_count"]}/{rr["gate_count"]}: no new local contacts, 8 native pose seam gaps0; actual eye owner min IoU .991.',font=font(19,True),fill='#244f43')
d.text((left,tb+7*(ch+lab)+36),'Scoped optical geometry only. Existing neck overlap, visible lid shading and lack of native facial expressions remain.',font=font(17),fill='#40575c')
board.save(D/'actual-three-way-head-comparison.jpg',quality=93)
