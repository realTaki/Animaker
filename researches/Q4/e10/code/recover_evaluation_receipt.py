"""Restore final JSON receipt from immutable actual evaluation arrays/PNGs/boards after NumPy bool serialization error.
Reuses all90 stored held images, rechecks source visibility support by identical source raster (all source pixels exact),
recomputes locked geometry/contact arithmetic. No candidate render, fit, held camera or board changes.
"""
from pathlib import Path
import json,hashlib,numpy as np
D=Path(__file__).resolve().parent
src=(D/'evaluate.py').read_text()
replacements=[
 ("out.mkdir(exist_ok=False)","assert out.is_dir() and not (out/'evaluation.json').exists()"),
 ("rawdir.mkdir()","assert rawdir.is_dir() and len(list(rawdir.glob('*.png')))==90"),
 ("a,vis=render(m,p,c);images[name,'source',y]=a","a,vis=render(m,p,c);images[name,'source',y]=a"),
 ("fn=rawdir/f'{name}-source-{y:+d}.png';Image.fromarray(a).save(fn)","fn=rawdir/f'{name}-source-{y:+d}.png';assert np.array_equal(a,image(fn))"),
 ("b,bv=render(m,q,c);images[name,arm,y]=b","if y not in HELD:continue\n    b=image(rawdir/f'{name}-{arm}-{y:+d}.png');images[name,arm,y]=b"),
 ("fn=rawdir/f'{name}-{arm}-{y:+d}.png';Image.fromarray(b).save(fn);rows[str(y)]","fn=rawdir/f'{name}-{arm}-{y:+d}.png';rows[str(y)]"),
 ("for kind in ('train','held'):board(out,results,images,kind)","for kind in ('train','held'):assert (out/f'actual-{kind}-comparison.jpg').is_file()"),
 ("support>=3,'sourceRelativePhysical'","bool(support>=3),'sourceRelativePhysical'"),
 ("write_json(out/'evaluation.json',result);print(json.dumps(","(out/'evaluation.json').write_text(json.dumps(result,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\\n');print(json.dumps(")]
for old,new in replacements:
 assert src.count(old)==1,old
 src=src.replace(old,new)
exec(compile(src,str(D/'evaluate.py'),'exec'),{'__name__':'__main__','__file__':str(D/'evaluate.py')})
receipt={'operation':'Serialization-only recovery from immutable first actual results; identical original evaluator physical computations; no target or candidate modification, all90 held PNGs retained, no candidate render, actual source visibility and source RGB exact replay; original boards preserved.','originalEvaluatorSHA':hashlib.sha256((D/'evaluate.py').read_bytes()).hexdigest(),'recoverySHA':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'sourceResultSHA':hashlib.sha256((D/'evaluated/evaluation.json').read_bytes()).hexdigest(),'originalOutputBoardsSHA':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in(D/'evaluated').glob('actual-*.jpg')}}
(D/'evaluation-serialization-recovery.json').write_text(json.dumps(receipt,indent=2)+'\n')
