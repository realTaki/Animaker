"""Seal actual exact outputs and create an opaque independent evaluation roster."""
from pathlib import Path
import hashlib,json,shutil,datetime,secrets,argparse
from PIL import Image,ImageDraw,ImageFont,ImageOps
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);args=p.parse_args();R=Path(__file__).resolve().parent;repo=args.repo
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();cfg=json.loads((R/'prompts.json').read_text());anchors={x['role']:x for x in cfg['anchors']};assert len(cfg['acquisition_order'])==8
rows=[]
for slot in cfg['acquisition_order']:
 role,arm=slot.split('/');v=json.loads((R/f'receipts/{role}-{arm}.json').read_text());raw=R/v['raw'];assert sha(raw)==v['raw_sha256'];assert v['provider']=="built-in image_gen.imagegen"
 rr=[]
 for n in v['source_refs']:
  x=(R/n) if n.startswith('raw/') else repo/n;h=sha(x);rr.append({'path':n,'sha256':h})
 assert rr[0]['sha256']==anchors[role]['sha256'];assert len(rr)==len(cfg['reference_order'][arm]);dt=(datetime.datetime.fromisoformat(v['end'].replace('Z','+00:00'))-datetime.datetime.fromisoformat(v['start'].replace('Z','+00:00'))).total_seconds()
 with Image.open(raw) as im:wh=im.size;mode=im.mode
 rows.append({**v,'actual_refs':rr,'prompt_sha256':hashlib.sha256(cfg['prompts'][arm].encode()).hexdigest(),'elapsed_seconds':dt,'width':wh[0],'height':wh[1],'mode':mode,'status':'raw-success'})
S={'prereg_sha256':sha(R/'prereg.sha256'),'prompts_sha256':sha(R/'prompts.json'),'acquired_calls':len(rows),'successes':sum(x['status']=='raw-success'for x in rows),'failures':0,'rows':rows,'budget':{role:{'A_calls':1,'B_calls':3,'A_generation_seconds':sum(x['elapsed_seconds']for x in rows if x['role']==role and x['arm']=='A'),'B_generation_seconds':sum(x['elapsed_seconds']for x in rows if x['role']==role and x['arm']!='A')}for role in anchors},'scope':'Observed built-in tool wall time, model revision/seed/cost not exposed. No rerolls. Exact raw returned files preserved.'}
(R/'acquisition-seal.json').write_text(json.dumps(S,indent=2)+'\n')
blind=R/'blind-review';blind.mkdir(exist_ok=False);key={};roster=[];rnd=secrets.SystemRandom();
for role in ['willow','manju']:
 a=anchors[role];src=repo/a['repo_path'];dst=blind/('anchor-'+role+src.suffix.lower());shutil.copyfile(src,dst);assert sha(dst)==a['sha256'];
 cases=['A','B3'];rnd.shuffle(cases)
 for arm in cases:
  ident=secrets.token_hex(3).upper();f=R/f'raw/{role}-{arm}.png';dest=blind/f'{role}-{ident}.png';shutil.copyfile(f,dest);h=sha(dest);assert h==sha(f);key[ident]={'role':role,'arm':arm,'source_file':str(f.relative_to(R)),'sha256':h};roster.append({'role':role,'opaque_id':ident,'sheet':dest.name,'sheet_sha256':h,'original_anchor':dst.name,'anchor_sha256':a['sha256'],'source_context':'actual front design anchor; not known 3D truth; source image-left is anatomical selection' })
(R/'sealed-review-key.json').write_text(json.dumps({'acquisition_seal_sha256':sha(R/'acquisition-seal.json'),'map':key,'blinding':'Logical opaque names only: arm map and source paths held outside the review folder; author not blind, independent readers only review supplied inputs.'},indent=2)+'\n')
(blind/'roster.json').write_text(json.dumps({'rows':roster,'domains':['anchor-visible','unobserved-hidden-content'],'scope':'Original matched role anchor and final outputs only. No intermediate sheet or arm metadata.'},indent=2)+'\n')
q=R/'preregistration.md';s=q.read_text();rub=s[s.index('## Primary blind'):s.index('Primary exploration success')];(blind/'rubric.md').write_text('''# Independent review (opaque final panels)\n\nUse only the original two anchors and these four actual final output PNGs, no surrounding experiment files. Original reference anchors are the source for visible appearance, not measured 3D or hidden shape. Verify exact hashes in roster. Inspect full raw image with zoom. Rate the 12 visible/registered-part items below as consistent / contradiction / unknown (not a guess), each with reason and actual image region. Separately check whether all twelve labels appear in the expected 4x3 equal-grid tile order: FLAT FACE, FRONT GUIDE, SIDE GUIDE, VISIBLE EYE, COMPLETE EYE, SCLERA, IRIS, PUPIL, HIGHLIGHTS, LID, LASH, BROW. `layout_ok` true/false/unknown; note clipped/missing/duplicate. One source image-left eye; do not score profile or amodal completion as known ground truth. If possible, mark 11 visible landmarks in original anchor and FLAT FACE panel in raw image pixel coords; crown, chin, image-left outer/inner canthus, image-right inner/outer canthus, image-left/right pupil center, nose apex, mouth center, and image-left brow medial end. Mark not visible as null. Keep optional measures separate. Do not read generation prompts, raw intermediate images, or arm labels. Freeze decisions per opaque ID and supply exact SHA. No need to guess which workflow produced which.\n\n'''+rub.replace('Independent','Independent'))
# Read-only analysis board for independent review. Exact raw inputs retained separately.
W,H=2220,1450;im=Image.new('RGB',(W,H),'#f5f4ef');d=ImageDraw.Draw(im);font='/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf';bold='/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf';F=lambda n,b=False:ImageFont.truetype(bold if b else font,n)
d.text((24,10),'Opaque matched face / eye-part reference sheets',font=F(30,True),fill='#22262a');d.text((25,52),'Original visible anchor vs two anonymous outputs; hidden shape and side profile remain unobserved.',font=F(21),fill='#343a40')
for i,role in enumerate(['willow','manju']):
 rr=[x for x in roster if x['role']==role];y=92+i*674;d.text((24,y),role.upper()+'  |  original anchor',font=F(24,True),fill='#22262a');x=25
 files=[(rr[0]['original_anchor'],x,370)]+[(r['sheet'],405+890*k,875)for k,r in enumerate(rr)]
 for j,(f,x,w)in enumerate(files):
  if j:d.text((x,y),rr[j-1]['opaque_id'],font=F(25,True),fill='#202020')
  z=Image.open(blind/f).convert('RGB');z.thumbnail((w,620),Image.Resampling.LANCZOS);im.paste(z,(x+(w-z.width)//2,y+33))
 d.line((18,y+665,W-20,y+665),fill='#c1c0bb',width=2)
im.save(blind/'opaque-contact.jpg',quality=90,optimize=True)
files=[blind/x for x in ['roster.json','rubric.md','opaque-contact.jpg']]+[x for x in blind.iterdir()if x.suffix.lower()in ['.png','.jpg'] and x.name!='opaque-contact.jpg']
(blind/'manifest.sha256').write_text(''.join(f'{sha(x)}  {x.name}\n'for x in sorted(files)))
print('Acquisition seal:',sha(R/'acquisition-seal.json'));print('Blind manifest:',sha(blind/'manifest.sha256'));print('blind contact:',sha(blind/'opaque-contact.jpg'));print('Calls',len(rows),'Raw',sum(x['bytes']for x in rows),'budget',S['budget'])
