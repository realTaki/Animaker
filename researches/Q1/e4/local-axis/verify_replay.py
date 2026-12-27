"""Compare actual replay candidates and all numeric result fields to the archive."""
import argparse,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k!='elapsed_sec'}
 if isinstance(x,list):return [clean(y)for y in x]
 return x
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);a=p.parse_args()
 f=json.loads((HERE/'recorded-fit-receipt.json').read_text());g=json.loads((a.work/'candidates/fit-receipt.json').read_text())
 if clean(f)!=clean(g):raise ValueError('Fit receipt differs')
 for n,r in f['arms'].items():
  if sha(a.work/'candidates'/f'{n}.npz')!=r['sha256']:raise ValueError('Candidate bytes differ')
 old=json.loads((HERE/'recorded-result.json').read_text());new=json.loads((a.work/'evaluation/result.json').read_text())
 if clean(old)!=clean(new):raise ValueError('Held result differs')
 print('Three real generated-fit candidates and all actual held metrics match.')
if __name__=='__main__':main()
