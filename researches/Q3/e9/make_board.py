"""Actual ordinary stock capture, source video context and frozen mask diagnostics."""
from pathlib import Path
import argparse,json,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
from evaluate import raster
ROOT=Path(__file__).resolve().parent;D=ROOT/'run';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--willow-source',type=Path,required=True);p.add_argument('--manju-source',type=Path,required=True);a=p.parse_args()
 result=json.loads((D/'evaluation/result.json').read_text());receipt=json.loads((D/'capture-receipt.json').read_text());assert receipt['actual_png_sha256']==sha(D/'actual-stock.png');GLB=receipt['actual_loaded_glb_sha256'];assert all(sha(D/'exports'/f'{k}-actual.glb')==v for k,v in GLB.items())
 data=Image.open(D/'actual-stock.png').convert('RGB');assert data.size==(1760,1320)
 o=json.loads((D/'observation/packet.json').read_text());font=lambda n,b=False:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-'+('Bold'if b else'Regular')+'.ttf',n)
 W=220;H=220;L=218;top=279;rowheight=249;bottom=272
 B=Image.new('RGB',(L+8*W,top+6*rowheight+bottom),(30,36,47));d=ImageDraw.Draw(B)
 d.text((13,8),'EDITABLE GROOM REUSE | 8 KNOWN SOURCE SECTIONS (ACTUAL NATIVE MESHES)',font=font(29,True),fill='white')
 d.text((13,43),'A Native, B Flat guide card, C Closed paired cubic crescent. Six real authored locks, original role reference context.',font=font(21),fill='#d5e2ef')
 d.text((13,74),'C beats B on all six held silhouette means; absolute 51/59 gate FAIL; both role means below .95; 3 new Willow contact categories.',font=font(19),fill='#fabc7b')
 d.text((13,102),'Actual ordinary GLB capture (same camera). A source mesh is the reuse target, not a claim of original design/AAA art. Tip edit target is prescribed.',font=font(17),fill='#c8d3dd')
 # Source-context crops, not ground-truth silhouette calibration.
 wi=Image.open(a.willow_source).convert('RGB');mj=Image.open(a.manju_source).convert('RGB')
 # f599 actual rear crop plus native Manju actual head-with-hair side/back
 # contact board; only contextual original reference, no scoring truth.
 for im,x,label in [(wi.crop((78,17,382,418)),L+8,'Willow actual rear f599'),(mj.crop((1038,0,1300,246)),L+560,'Manju actual rear source')]:
  im.thumbnail((136,118));B.paste(im,(x,124));d.text((x+155,165),label,font=font(17,True),fill='#ebf0f5')
 for j,txt in enumerate(['A native 0°','B card 0°','C closed 0°','A native +90°','B card +90°','C closed +90°','A edited +45°','C edited +45°']):
  x=L+j*W;d.text((x+6,top-24),txt,font=font(18,True),fill='white')
 labels={'W-long':'Long S blade','W-central':'Center curl','W-cowlick':'Cowlick','M-long':'Crossing rear lock','M-central':'Central plication','M-cowlick':'Crown stray'}
 for i,q in enumerate(o['locks']):
  y=top+i*rowheight;z=result['rows'];b=z[q['id']+'/B'];c=z[q['id']+'/C']
  d.text((12,y+10),q['role'].upper(),font=font(19,True),fill='#afd9da'if q['role']=='Willow'else '#e1c7ec')
  d.text((12,y+34),labels[q['id']],font=font(18,True),fill='white')
  d.text((12,y+61),f'Triangles A/C {q["native_triangle_cap"]}',font=font(16),fill='#c8d3dd')
  d.text((12,y+82),f'B {b["rest"]["topology"]["T"]} triangles',font=font(16),fill='#c8d3dd')
  d.text((12,y+109),'Mean held IoU',font=font(16,True),fill='white')
  d.text((12,y+132),f'B {b["rest"]["mean_iou"]:.3f} → C {c["rest"]["mean_iou"]:.3f}',font=font(17,True),fill='#91dfad')
  d.text((12,y+164),f'C RMS/H {c["rest"]["surface_rms_H"]:.4f}',font=font(16),fill='#c8d3dd')
  d.text((12,y+188),'Tip & proximal Δ 0',font=font(16),fill='#91dfad')
  B.paste(data.crop((0,i*H,1760,(i+1)*H)),(L,y));d.line((L,y+H,L+1760,y+H),fill='#727982',width=1)
 # Actual native masks and compact C missing/extra overlay. Derive from
 # immutable native/candidate truth with exact fixed camera; confirm score.
 y=top+6*rowheight+8;d.text((12,y),'Held-view failure diagnostics: red missing | blue extra | gray overlap',font=font(20,True),fill='white')
 for ix,id in enumerate(['W-long','M-cowlick']):
  op=next(z for z in o['locks']if z['id']==id);row=result['rows'][id+'/C']['rest'];worst=min(row['views'],key=lambda v:v['iou'])
  n=np.load(D/'eval-only'/f'{id}-native.npz');c=np.load(D/'candidate'/f'{id}-C.npz')
  tm=raster(n['P'],n['F'],op,*worst['pose']);pm=raster(c['rest'],c['F'],op,*worst['pose'])
  assert abs((tm&pm).sum()/(tm|pm).sum()-worst['iou'])<1e-13
  a1=np.full((*tm.shape,3),[222,222,219],np.uint8);a1[tm&pm]=[111,120,130];a1[tm&~pm]=[230,73,65];a1[pm&~tm]=[61,146,240]
  im=Image.fromarray(a1).resize((215,215),Image.Resampling.NEAREST);x=14+ix*445;B.paste(im,(x,y+32));d.text((x+225,y+40),id,font=font(19,True),fill='white');d.text((x+225,y+67),f'yaw/elev {worst["pose"]}',font=font(16),fill='#d7e0ea');d.text((x+225,y+90),f'IoU {worst["iou"]:.3f}',font=font(20,True),fill='#fabc7b')
 d.text((934,y+43),'Both roles: exact zero tip-error and protected proximal displacement.',font=font(18,True),fill='#d4e9ec')
 d.text((934,y+75),'C closed and self0; no increased head contacts.',font=font(18),fill='#cbd9e1')
 d.text((934,y+107),'Willow selected interclump contacts 28 → 82 (new 54).',font=font(18,True),fill='#fabc7b')
 d.text((934,y+143),'Manju source selected group already had 3477 strict contacts.',font=font(18),fill='#cbd9e1')
 d.text((934,y+177),'Native fixture fidelity only. No full art, image inverse, rig or new donor transfer.',font=font(17),fill='#cbd9e1')
 out=D/'actual-comparison.jpg';B.save(out,quality=93,optimize=True);rec={'actual_board_sha256':sha(out),'actual_capture_sha256':sha(D/'actual-stock.png'),'actual_capture_receipt_sha256':sha(D/'capture-receipt.json'),'result_sha256':sha(D/'evaluation/result.json'),'original_reference_context_sha256':{'Willow':sha(a.willow_source),'Manju':sha(a.manju_source)},'source_context_only':True,'native_export_sha256':GLB['A'],'card_export_sha256':GLB['B'],'crescent_export_sha256':GLB['C'],'board':out.name};(D/'board-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');print('board',sha(out))
if __name__=='__main__':main()
