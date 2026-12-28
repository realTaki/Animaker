"""Portable exact-input replay. No source asset downloads; choose local paths."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 paths=['willow-hair','willow-guide','willow-head','willow-head-array','willow-video','manju-hair','manju-guide','manju-sweep','manju-video','strict-gate']
 for q in paths:p.add_argument('--'+q,required=True,type=Path)
 p.add_argument('--out',required=True,type=Path);args=p.parse_args();o=args.out.resolve();assert not o.exists(),f'new output directory required: {o}'
 for line in (ROOT/'prereg.sha256').read_text().splitlines():
  h,n=line.split('  ',1);assert sha(ROOT/n)==h,f'original frozen source differs: {n}'
 cmd=[sys.executable,str(ROOT/'prepare.py')]
 for n in paths[:-1]:cmd+=['--'+n,str(getattr(args,n.replace('-','_')).resolve())]
 cmd+=['--out',str(o)];subprocess.run(cmd,check=True,cwd=ROOT)
 def py(name,*v):subprocess.run([sys.executable,str(ROOT/name),*map(str,v)],check=True,cwd=ROOT)
 def node(manifest):subprocess.run(['node',str(ROOT/'validate.mjs'),str(manifest)],check=True,cwd=ROOT)
 obs=o/'observation'/'packet.json';fit=o/'candidate';exports=o/'exports';truth=o/'eval-only';result=o/'evaluation'
 py('fit.py','--observations',obs,'--out',fit)
 py('export.py','--observations',obs,'--fit',fit,'--out',exports);node(exports/'candidate-export-freeze.json')
 py('evaluate.py','--observations',obs,'--fit',fit,'--exports',exports,'--truth',truth,'--out',result,'--strict-gate',args.strict_gate.resolve())
 py('export.py','--observations',obs,'--fit',fit,'--out',exports,'--truth',truth);node(exports/'native-reference-receipt.json')
 old=json.loads((ROOT/'run/evaluation/result.json').read_text());new=json.loads((result/'result.json').read_text())
 eq={k:old[k]==new[k] for k in ['rows','selected_context_contacts','gates','pass_count','gate_count']}
 oldexp=json.loads((ROOT/'run/exports/candidate-export-freeze.json').read_text());newexp=json.loads((exports/'candidate-export-freeze.json').read_text())
 ex={x['arm']:x['sha256'] for x in oldexp['exports']}=={x['arm']:x['sha256'] for x in newexp['exports']}
 oldnat=json.loads((ROOT/'run/exports/native-reference-receipt.json').read_text());newnat=json.loads((exports/'native-reference-receipt.json').read_text())
 native=oldnat['exports'][0]['sha256']==newnat['exports'][0]['sha256']
 res={'exact_scientific_fields':eq,'exact_candidate_GLBS':ex,'exact_native_reference_GLBS':native,'same_observation_packet':new['observations_sha256']==old['observations_sha256'],'historical_result_sha256':sha(ROOT/'run/evaluation/result.json'),'actual_replay_result_sha256':sha(result/'result.json'),'note':'Timing/host peak RSS and timing-bound freeze hashes naturally differ; compare actual scientific fields and ordinary binary shape outputs.'}
 (o/'replay-check.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2));assert all(eq.values()) and ex and native and res['same_observation_packet']
if __name__=='__main__':main()
