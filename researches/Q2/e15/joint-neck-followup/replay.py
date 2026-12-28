"""Read-only archive/input qualification; prepare an empty external replay directory.

The original fitting and evaluator scripts are unchanged. Nothing fits or renders here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

D = Path(__file__).resolve().parent
sha = lambda data: hashlib.sha256(data).hexdigest()

def pinned(repo, ref):
    obj = f"{ref['gitCommit']}:{ref['repoPath']}"
    blob = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', obj], text=True).strip()
    assert blob == ref['gitBlob'], obj
    data = subprocess.check_output(['git', '-C', str(repo), 'show', obj])
    assert sha(data) == ref['sha256'], obj
    return data

def verify_archive(repo):
    lineage = json.loads((D / 'archive-lineage.json').read_text())
    assert sha((D / lineage['originalManifest']).read_bytes()) == lineage['originalManifestSHA256']
    locks = {p.strip(): h for h, p in (l.split(None, 1) for l in (D/'prereg-source.sha256').read_text().splitlines())}
    refs = {}
    for row in lineage['files']:
        name = row['original']
        if row['archive'] == 'pinned existing source':
            data = pinned(repo, row['pinned']); refs[name] = data
        elif row['archive'].startswith('appended reader'):
            continue  # original one-off reader staging identity remains in manifest
        else:
            data = (D/row['file']).read_bytes()
            if row['archive'] == 'byte-exact original prefix plus owner replay guidance':
                data = data[:row['originalBytes']]
        assert sha(data) == row['sha256'], name
        if name in locks:
            assert locks.pop(name) == row['sha256'], name
    assert not locks, locks
    return refs

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True, help='Original marker-head study with native source, acquisition and pinned QA helper')
    p.add_argument('--baseline-b', type=Path, required=True, help='Original lower-only neck study with native candidate and receipts')
    p.add_argument('--renderer', type=Path, required=True, help='Exact previous broad-carrier renderer study')
    p.add_argument('--source-video', type=Path, required=True, help='Exact archived role reference video')
    p.add_argument('--out', type=Path, help='Optional new empty output directory outside canonical repository')
    a = p.parse_args()
    repo = a.repo.resolve(); refs=verify_archive(repo)
    cfg = json.loads((D/'config.json').read_text())
    paths = {'source_glb_sha256':a.source/'marker-head-joined.glb', 'source_ctrl_sha256':a.source/'editable-controls.npz', 'acquisition_sha256':a.source/'acquisition.npz', 'prior_receipt_sha256':a.source/'actual-evaluation.json', 'prior_independent_qa_sha256':a.source/'independent-qa.json', 'source_preflight_sha256':a.source/'preflight.json', 'source_video_sha256':a.source_video, 'B_candidate_sha256':a.baseline_b/'candidate.glb', 'prior_B_result_sha256':a.baseline_b/'result.json', 'B_frozen_train_receipt_sha256':a.baseline_b/'candidate-freeze.json', 'prior_renderer_sha256':a.renderer/'render-actual.py'}
    for key, path in paths.items():
        assert sha(path.read_bytes()) == cfg[key], key
    additional=json.loads((D/'external-eval-lineage.json').read_text())
    for row in additional:
        prefix, file = row['logical_source'].split('/',1)
        path = {'marker-head':a.source, 'broad-carrier':a.renderer}[prefix] / file
        assert sha(path.read_bytes()) == row['sha256'], row['logical_source']
    if a.out:
        out=a.out.resolve(); assert out!=repo and repo not in out.parents, 'Use a fresh external directory'
        out.mkdir(parents=True, exist_ok=True); assert not any(out.iterdir()), 'Refuse to overwrite existing files'
        for n in ('config.json','protocol.md','common.py','prepare.py','geometry.py','fit_joint.py','evaluate_joint.py','prereg-source.sha256','prereg.utc'):
            shutil.copyfile(D/n,out/n)
        for name,data in refs.items():
            (out/name).parent.mkdir(parents=True,exist_ok=True); (out/name).write_bytes(data)
        for row in (out/'prereg-source.sha256').read_text().splitlines():
            h,name=row.split(None,1); assert sha((out/name.strip()).read_bytes())==h
    print(f'Original archive and {len(refs)} pinned helpers, {len(paths)} external input identities and {len(additional)} transitive evaluation locks verified. No fitting or rendering.')

if __name__ == '__main__': main()
