"""Optional exact private-source parser replay; no downloading or source export."""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
AG=json.loads((HERE/'receipts/aggregate.json').read_text())
META=json.loads((HERE/'receipts/provenance.json').read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def verify(p,h):
    if sha(p)!=h:raise ValueError(f'Unexpected bytes: {p.name}')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',required=True,type=Path,help='Directory of the 18 lawful local originals named in aggregate.json (flat roster)')
    p.add_argument('--hair-receipts',required=True,type=Path,nargs=3,help='Original external scalar hair receipts (ordered by digest in aggregate.json)')
    p.add_argument('--out',required=True,type=Path,help='Fresh output directory; do not publish intermediate source-level records')
    p.add_argument('--repo',type=Path,default=REPO,help='Canonical repo containing pinned shared helpers and prior Q2/e18 audited receipts')
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args();repo=a.repo.resolve();root=a.inputs.resolve();out=a.out.resolve()
    for name,rec in META['archived_code_lineage'].items():verify(HERE/'code'/name,rec['archive_sha256'])
    for rel,h in META['pinned_existing_helpers'].items():verify(repo/rel,h)
    verify(HERE/'receipts/source-classes.json',META['source_classes_sha256'])
    actual_qa=[v.resolve() for v in a.hair_receipts]
    for v,h in zip(actual_qa,AG['independent_hair_scalar_receipt_sha256']):verify(v,h)
    for f in AG['source_inputs']:
        src=root/f['filename']
        if src.stat().st_size!=f['bytes']:raise ValueError(f"Input size differs: {src.name}")
        verify(src,f['sha256'])
    if a.check_only:
        print('18 exact original inputs, three external evidence receipts, methods and shared helpers verified. No source parsing.')
        return
    out.mkdir(parents=True,exist_ok=False);private=out/'private';c=private/'census';c.mkdir(parents=True)
    for f in AG['source_inputs']:(private/f['filename']).symlink_to(root/f['filename'])
    (c/'input-order.json').write_text(json.dumps([f['filename'] for f in AG['source_inputs']]))
    shutil.copyfile(HERE/'receipts/source-classes.json',c/'provenance.json')
    for n in ('donor-source-audit.json','girla-source-audit.json'):
        shutil.copyfile(repo/'researches/Q2/e18/receipts'/n,private/n)
    env=os.environ.copy();env.update(ANIMAKE_DONOR_WORK=str(out),ANIMAKE_QA_DIR=str(repo/'base/qa'),ANIMAKE_HAIR_RECEIPTS=json.dumps([str(v) for v in actual_qa]),PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH']=str(repo/'researches/Q2/e18/code')+os.pathsep+env.get('PYTHONPATH','')
    for n in ('source_census.py','integrate_census.py'):
        with (out/f'{n}.log').open('wb') as log:
            subprocess.run([sys.executable,str(HERE/'code'/n)],env=env,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    # Private source-level JSON contains archive paths to the locally acquired inputs.
    # Compare the source-free numeric CSV, not that machine-dependent intermediate.
    result=c/'reference-census.csv';verify(result,META['csv_sha256'])
    print('Source-free numeric CSV exact; original source-level private diagnostics were not published.')
if __name__=='__main__':main()
