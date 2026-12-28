"""Reproduce immutable scientific fields from the actual recorded RGB annotations."""
import hashlib,json,subprocess,sys,tempfile
from pathlib import Path
P=Path(__file__).resolve().parent
sha=lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest()
load=lambda q:json.loads(Path(q).read_text())
def main():
    checks={}
    for l in (P/'prereg.sha256').read_text().splitlines():
        expected,name=l.split(None,1);name=name.strip()
        checks[name]=sha(P/name)==expected
    assert all(checks.values()),checks
    assert sha(P/'measurements.json')=='6ba64397531c2f4ced78f9dddee0926827ceffec04b97dfbf729e93846078674'
    assert sha(P/'predictions-frozen.json')=='ddda9fc7c420d7c58f0eab45394e8adae199a7a1d8784ef1714eb28f43a61e79'
    assert sha(P/'result.json')=='9ddacb054a4fb078bd59f2ed10fbd4c6e4d8ebf97f133e67098406c0b5f535dc'
    assert sha(P/'blind/reviewer-qa62.json')=='1ffd2689b4ae2f004d6015a16531761d6c26069c7ab23e7a4a7e845f49d4fc9b'
    for x in load(P/'generation-receipt.json')['exact_outputs']:
        assert sha(P/x['path'])==x['sha256']
    with tempfile.TemporaryDirectory(prefix='animaker-q6e1-replay-') as d:
        d=Path(d);pred=d/'p.json';out=d/'r.json'
        subprocess.run([sys.executable,str(P/'score.py'),'predict','--config',str(P/'config.json'),'--measurements',str(P/'measurements.json'),'--out',str(pred)],check=True)
        subprocess.run([sys.executable,str(P/'score.py'),'evaluate','--config',str(P/'config.json'),'--predictions',str(pred),'--labels',str(P/'blind/reviewer-qa62.json'),'--out',str(out)],check=True)
        A=load(pred);B=load(P/'predictions-frozen.json');assert {k:v for k,v in A.items()if k!='seconds'}=={k:v for k,v in B.items()if k!='seconds'}
        A=load(out);B=load(P/'result.json');assert A['result']==B['result'];assert A['labels_sha256']==B['labels_sha256']
        L=load(P/'blind/reviewer-qa62.json');assert L['style_distinct']['Manju'] is True and L['style_distinct']['Willow'] is True
        print('Actual Q6/e1 exact scientific field replay PASS; all %d query rows; %s; %d/%d gates.'%(len(load(pred)['rows']),A['result']['disposition'],sum(A['result']['gates'].values()),len(A['result']['gates'])))
if __name__=='__main__':main()
