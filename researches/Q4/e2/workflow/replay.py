"""Reproduce exact three-arm actual Pilot experiment from external original GLB."""
import argparse,subprocess,sys,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--capture',action='store_true');a=p.parse_args()
a.out=a.out.resolve();a.baseline=a.baseline.resolve();a.reference=a.reference.resolve();a.repo=a.repo.resolve();w=Path(__file__).resolve().parent
def run(script,*args):subprocess.run([sys.executable,str(w/script),*map(str,args)],check=True)
run('study.py','build','--baseline',a.baseline,'--reference',a.reference,'--out',a.out)
run('study.py','evaluate','--out',a.out,'--qa',a.repo/'base/qa')
run('readback.py','--out',a.out,'--qa',a.repo/'base/qa','--baseline',a.baseline)
run('shape_specific.py','--run',a.out,'--reference',a.reference)
run('evaluate_C.py','--run',a.out,'--qa',a.repo/'base/qa')
if a.capture:
 for variant in ['','-full']:
  o=a.out/('view'+variant+'.js')
  subprocess.run([str(a.repo/'node_modules/.bin/esbuild'),str(w/('view'+variant+'.ts')),'--bundle','--outfile='+str(o),'--format=iife','--platform=browser'],check=True,cwd=a.repo)
  for k in 'ABC':run('render'+variant+'.py',a.out/(k+'.glb'),a.out/(k+('-actual' if not variant else variant)),'--bundle',o)
 run('finalize.py','--run',a.out,'--reference',a.reference)
