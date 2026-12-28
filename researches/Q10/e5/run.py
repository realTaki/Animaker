"""Actual Q10/e5 source-only runner; external exact user-role asset, original observed crops and existing stock runtime."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def load(f):return json.loads(Path(f).read_text())
def main():
 a=argparse.ArgumentParser();a.add_argument('--source',type=Path,required=True);a.add_argument('--source-crops',type=Path,required=True);a.add_argument('--prior-result',type=Path,required=True);a.add_argument('--node-modules',type=Path,required=True);a.add_argument('--workdir',type=Path);a.add_argument('--verify-inputs-only',action='store_true');p=a.parse_args()
 q=load(R/'code'/'protocol.json');f=load(R/'receipts'/'frozen.json');r=load(R/'results'/'result.json');adapter=load(R/'code'/'pose-raster-adapter.json')
 assert sha(p.source)==q['fixture']['sourceGLBSHA256'] and sha(p.prior_result)==q['prior']['priorCanonicalResultSHA256']
 prior=load(p.prior_result)['exploratoryAppearance'];assert prior['coefficientsPx']==q['palette']['roleSourceCoefficientsPx'] and prior['colorsRGB']['lit']==q['palette']['litRGB'] and prior['colorsRGB']['shade']==q['palette']['shadeRGB']
 assert all(sha(p.source_crops/k)==v for k,v in q['sourceHashes'].items())
 for k,v in f['files'].items():
  if k not in ('viewer.js','actual-page.html'):assert sha(R/'code'/k)==v,k
 assert sha(R/'receipts'/'frozen.json')==r['frozenSHA256'] and adapter['actualCaptureSHA256']==r['nativePrivatePixelReceiptSHA256']
 assert load(p.node_modules/'three'/'package.json')['version']=='0.179.1' and load(p.node_modules/'esbuild'/'package.json')['version']=='0.28.2'
 print('Exact input GLB, historical source colors/region and actual reference crop lineage, existing dependency versions, original locked code verified.',flush=True)
 if p.verify_inputs_only:return
 assert p.workdir and not p.workdir.exists();w=p.workdir.resolve();w.mkdir(parents=True);src=p.source.resolve();crops=p.source_crops.resolve()
 for m in (R/'code').iterdir():shutil.copy2(m,w/m.name)
 (w/'node_modules').symlink_to(p.node_modules.resolve(),target_is_directory=True)
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 def run(cmd):subprocess.run(cmd,cwd=w,env=env,check=True)
 run([str(w/'node_modules'/'.bin'/'esbuild'),'viewer.ts','--bundle','--format=iife','--outfile=viewer.js'])
 assert sha(w/'viewer.js')==f['files']['viewer.js'];run([sys.executable,'build_page.py','--source',str(src),'--out','actual-page.html'])
 assert sha(w/'actual-page.html')==f['files']['actual-page.html'];shutil.copy2(R/'receipts'/'frozen.json',w/'frozen.json')
 (w/'evaluation').mkdir();run([str(w/'capture.sh'),'actual-page.html','evaluation/actual-stock-sheet.png','evaluation/stock-pixels-private.json','1680','1400',q['fixture']['sourceGLBSHA256']])
 # Original frozen reporting-only adapter: exact no-op on scientific held/source/sweep metric; one-pixel pose edge handling.
 original=(w/'evaluate.py').read_text();assert hashlib.sha256(original.encode()).hexdigest()==adapter['originalScriptSHA256'] and original.count(adapter['old'])==1
 s=original.replace(adapter['old'],adapter['new']);assert hashlib.sha256(s.encode()).hexdigest()==adapter['derivativeScriptSHA256'];(w/'evaluate-fixed.py').write_text(s)
 run([sys.executable,'evaluate-fixed.py','--source',str(src),'--source-crops',str(crops)]);now=load(w/'evaluation/result.json')
 for k in ('actualNativeGeometry','actualStockDefault','conditionRows','heldReadability','heldDarkContrastWorstDifference','sourceDesignCheck','sweepRows','sweepAggregate','pose','numericGates'):assert now[k]==r[k],k
 run([sys.executable,'compose.py','--source-crops',str(crops)])
 print('Exact actual measured numeric result replayed. Historical strict negative preserved; fresh visual review remains separate.')
if __name__=='__main__':main()
