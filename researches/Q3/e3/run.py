#!/usr/bin/env python3
"""Replay actual Manju R85 diagnostic and rejected single-lock geometry ablation, outside repository."""
import argparse,hashlib,json,os,re,shutil,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def execute(args,env,cwd):
 print('+',*[str(x)for x in args],flush=True);subprocess.run([str(x)for x in args],check=True,env=env,cwd=cwd)
def relocate_instrumentation(role,root,work):
 original=role/'layered-hair.mjs';target=work/'hair-r85-layer-stage-private.mjs'
 shutil.copyfile(original,target)
 execute(['patch','--silent',target,HERE/'code/stage-probes.patch'],os.environ.copy(),work)
 # Keep exact probe patch, relocate imports only (do not edit role's source tree).
 def imp(m):
  p=m.group(1)
  if p=='three':q=root/'node_modules/three/build/three.module.js'
  elif p.startswith('.'):q=(role/p).resolve()
  else:raise ValueError(f'Unexpected original module import {p}')
  assert q.is_file(),q
  return "from '"+q.as_uri()+"'"
 text=re.sub(r"from '([^']+)'",imp,target.read_text());target.write_text(text)
 runner=(HERE/'code/hair-r85-stage-runner.mjs').read_text()
 for old,new in [('../animaker-manju-62/reference/manju/semantic-face.mjs',(role/'semantic-face.mjs').as_uri()),('../animaker-manju-62/base/neutral-study/glb-compat.mjs',(root/'base/neutral-study/glb-compat.mjs').as_uri())]:
  assert old in runner;runner=runner.replace(old,new)
 (work/'hair-r85-stage-runner.mjs').write_text(runner)
def viewer(root,work,env):
 s=(HERE/'code/hair-lock0-ablation-viewer.mjs').read_text().replace('../animaker-manju-62/',str(root)+'/')
 f=work/'hair-lock0-ablation-viewer.mjs';f.write_text(s)
 js=work/'hair-lock0-ablation-viewer.bundle.js'
 execute([root/'node_modules/.bin/esbuild',f,'--bundle','--format=iife','--minify',f'--outfile={js}'],env,work)
 (work/'hair-lock0-ablation-viewer.html').write_text('<!doctype html><meta charset="utf-8"><canvas></canvas><script>'+js.read_text().replace('</script','<\\/script')+'</script>')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--role-root',type=Path,help='Exact authorized historical compatible Animaker source root, dependencies installed.')
 p.add_argument('--role-dir',type=Path,help='Optional role source folder; defaults to reference/manju or scratch/manju. Must retain exact original layered-hair module bytes.')
 p.add_argument('--private-input-dir',type=Path,help='External private original ordinary GLB/audit and authorized source/ID reference images, original layout.')
 p.add_argument('--workdir',type=Path,help='New PRIVATE path outside repo; no overwrites.')
 p.add_argument('--scope',choices=['diagnosis','all'],default='all');p.add_argument('--chromium',type=Path,help='Existing authorized Chromium path for actual ordinary GPU capture in --scope all.')
 p.add_argument('--stored-results',action='store_true');a=p.parse_args()
 if a.stored_results:print((HERE/'receipts/actual-aggregate.json').read_text());return
 if not all([a.role_root,a.private_input_dir,a.workdir]):raise SystemExit('Required --role-root, --private-input-dir, --workdir')
 root=a.role_root.resolve();inputs=a.private_input_dir.resolve();work=a.workdir.resolve()
 if work.exists() or root in work.parents or work==root or inputs in work.parents or work==inputs or HERE in work.parents:raise SystemExit('Choose a new external private work directory.')
 role=a.role_dir.resolve()if a.role_dir else next((x for x in [root/'reference/manju',root/'scratch/manju']if (x/'layered-hair.mjs').is_file()),None)
 if role is None:raise SystemExit('Original compatible Manju role source directory not found.')
 spec=json.loads((HERE/'receipts/private-input-identities.json').read_text())
 if sha(role/'layered-hair.mjs')!=spec['originalRoleModuleSHA256']:raise SystemExit('Role source differs from historical exact R85 layered-hair module. Supply compatible original checkout; do not call different role an exact replay.')
 qa=root/'base/qa'
 if not (qa/'strict_crossing_gate.py').is_file():raise SystemExit('Canonical base/qa required')
 if a.scope=='all' and (not a.chromium or not a.chromium.is_file()):raise SystemExit('--scope all needs existing --chromium executable for actual ordinary capture')
 required=list(spec['inputs'])if a.scope=='all'else ['rear85-final-portable/semantic-rig.glb','rear85-final-audit/mesh-audit-input.json']
 for n in required:
  s=inputs/n
  if not s.is_file() or sha(s)!=spec['inputs'][n]['sha256']:raise SystemExit(f'Missing or nonmatching original private input: {n}')
 work.mkdir(mode=0o700)
 for n in required:
  t=work/n;t.parent.mkdir(parents=True,exist_ok=True);t.symlink_to(inputs/n)
 env=os.environ.copy();env.update(MANJU_ROLE_ROOT=str(root),MANJU_ROLE_DIR=str(role),MANJU_E3_WORKDIR=str(work),ANIMAKER_QA_DIR=str(qa))
 if a.chromium:env['MANJU_E3_CHROMIUM']=str(a.chromium.resolve())
 execute(['node',HERE/'code/base-sections.mjs'],env,work)
 if sha(work/'hair-r85-base-section-receipt.json')!='86373ddf5db4247edcef00ca6e6faa2ebfcbc5be61ebf64cc35fa72824aa6b98':raise SystemExit('Actual shared-sweep base-section receipt differs from original.')
 relocate_instrumentation(role,root,work)
 execute(['node',work/'hair-r85-stage-runner.mjs'],env,work)
 execute([sys.executable,HERE/'code/hair-r85-sweep-diagnostic.py'],env,work)
 if a.scope=='all':
  execute([sys.executable,HERE/'code/hair-lock0-contact-baseline.py'],env,work)
  execute([sys.executable,HERE/'code/hair-lock0-continuous-ablation.py'],env,work)
  viewer(root,work,env)
  execute([sys.executable,HERE/'code/hair-lock0-ablation-render.py'],env,work)
 # Source-free receipt hashes only, no raw private data transferred.
 files=['hair-r85-base-section-receipt.json','hair-r85-stage-trace.json','hair-r85-physical-sweep-diagnostic.json']
 if a.scope=='all':files+=['hair-lock0-contact-baseline.json','hair-lock0-continuous-ablation.json','hair-lock0-ablation-actual-receipt.json','hair-lock0-ablation-actual-source-curvature.jpg']
 h={n:sha(work/n)for n in files};(work/'replay-receipt.json').write_text(json.dumps({'scope':a.scope,'files':h},indent=2));print('Actual private replay complete',json.dumps(h,indent=1))
if __name__=='__main__':main()
