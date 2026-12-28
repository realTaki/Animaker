"""Reproduce the actual frozen native-motion comparison locally.
Requires the exact role source and ordinary GLB, installed project Three.js /
esbuild, and existing Python NumPy, SciPy. No downloads or new installs here."""
from pathlib import Path
import argparse,subprocess,sys,hashlib,json
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--asset',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 repo=a.repo.resolve();asset=a.asset.resolve();o=a.out.resolve();assert not o.exists();o.mkdir()
 for line in (R/'preheld.sha256').read_text().splitlines():
  h,n=line.split('  ',1);assert sha(R/n)==h,n
 cfg=json.loads((R/'config.json').read_text());assert sha(asset)==cfg['source_sha256'];assert all(sha(repo/n)==h for n,h in cfg['source_files'].items())
 def run(*cmd):subprocess.run([str(x)for x in cmd],cwd=R,check=True)
 run('node',R/'build.mjs',repo,o/'native-runtime.bundle.mjs')
 run('node',o/'native-runtime.bundle.mjs',R/'config.json',asset,o/'fit')
 run('node',R/'readback.mjs',R/'config.json',asset,o/'fit',o/'actual')
 run(sys.executable,R/'evaluate.py','--config',R/'config.json','--fit',o/'fit','--readback',o/'actual','--strict-gate',repo/'base/qa/strict_crossing_gate.py','--out',o/'evaluation')
 old=json.loads((R/'evaluation/result.json').read_text());new=json.loads((o/'evaluation/result.json').read_text())
 fa=json.loads((R/'fit/freeze.json').read_text());fb=json.loads((o/'fit/freeze.json').read_text())
 eq_assets=[(x['id'],x['actual_A_sha256'],x['actual_B_sha256'])for x in fa['conditions']]==[(x['id'],x['actual_A_sha256'],x['actual_B_sha256'])for x in fb['conditions']]
 keys=['actual_meshes','actual_vertices','actual_triangles','actual_affected_meshes','whole_actual_pair_roster','primary_positive_free_excess','relative_reduction','B_added_critical_exact_pairs','motion','rows','near_visible_witness_sample','gates','passed','total','decision']
 checks={k:old[k]==new[k]for k in keys};q={'candidate_GLBS_byte_exact':eq_assets,'scientific_receipt_fields_exact':checks,'source_sha256':cfg['source_sha256'],'actual_replay_result_sha256':sha(o/'evaluation/result.json'),'original_result_sha256':sha(R/'evaluation/result.json'),'scope':'Original real role source and exact ordinary GLB; timings / timing-bound receipt hashes naturally differ.'}
 (o/'replay-check.json').write_text(json.dumps(q,indent=2)+'\n');print(json.dumps(q,indent=2));assert eq_assets and all(checks.values())
if __name__=='__main__':main()
