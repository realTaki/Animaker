"""Postfreeze diagnostic board from byte-locked actual held ordinary images; no rerender or geometry modification."""
from model import *
r=json.loads((D/'results/evaluation.json').read_text());rows=[];detail={}
for cid in ('c1','c4'):
 for yaw in (-90,45):
  v=r['actualCases'][cid]['held'][str(yaw)];ps={}
  for tag,hh in [('source',v['actualSourceRGBSHA']),('A',v['arms']['A']['actualRGBSHA']),('B',v['arms']['B']['actualRGBSHA'])]:
   p=D/f'results/held/{cid}-{tag}-{yaw:+d}.png';assert sha(p)==hh;ps[tag]=np.asarray(Image.open(p).convert('RGB'))
  src=classes(ps['source'])[1];masks={};pics=[ps['source']]
  for tag in ('A','B'):
   mm=classes(ps[tag])[1];q=ps['source'].copy()
   a=src&~mm;b=mm&~src;q[a]=[231,60,70];q[b]=[36,151,244];q[:2]=q[-2:]=240;q[:,:2]=q[:,-2:]=240
   masks[tag]={'sourceOnlyGarmentPixels':int(inside(a).sum()),'candidateOnlyGarmentPixels':int(inside(b).sum())};pics+=[q]
  rows.append((f'{r["actualCases"][cid]["actualSourceTruth"]["actualAuthorKey"]} {yaw:+d}°; A XOR {sum(masks["A"].values())}, B XOR {sum(masks["B"].values())}',pics));detail[cid+':'+str(yaw)]=masks
rec={'sourceEvaluationSHA':sha(D/'results/evaluation.json'),'readOnlyActualSavedRGB':True,'actualXORRowWitness':detail,'scope':'Direct actual saved source/candidate garment silhouette XOR highlights, red source-only, blue candidate-only. No artistic exaggeration or new render/fit.'}
rec['boardSHA']=board(rows,['actual source RGB','A: red source / blue A','B: red source / blue B'],'Actual held boundary differences where bare skin was insufficient',D/'actual-held-difference-board.jpg',cell=320);save_json(D/'results/held-difference-witness.json',rec);print(rec)
