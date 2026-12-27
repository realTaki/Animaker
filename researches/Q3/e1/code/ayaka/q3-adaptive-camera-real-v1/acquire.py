"""Separate process source acquisition per selected camera; policy never imports source."""
from pathlib import Path
import json,sys,subprocess,hashlib,time
from policy import choose
from photometry import TRAIN,SIZE,SC
from fit import fit
D=Path(__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(arm):
 assert arm in ['M','H']
 if arm=='M':
  assert not (D/'train/H').exists() and not (D/'train/roster.json').exists()
  subprocess.run([sys.executable,str(D/'capture.py'),'roster'],check=True)
 else:
  fr=json.loads((D/'mixed-freeze-before-baseline.json').read_text())
  assert all(sha(D/k)==v for k,v in fr['files'].items()) and fr['HNotAcquired']
 roster=json.loads((D/'train/roster.json').read_text())['markers']
 d=D/f'train/{arm}';d.mkdir();obs=[];tim=time.perf_counter()
 for i in range(8):
  if arm=='M' and i<4:ang=[i*90,0];scores=[];reason='fixed-cardinal'
  elif arm=='M':ang,scores=choose(roster,obs);reason='adaptive-past-observations-only'
  else:ang=list(TRAIN[i]);scores=[];reason='fixed-horizontal'
  # Write decision before source capture; no candidate view actual observation has been acquired.
  p=d/f'decision-{i:02}.json'
  p.write_text(json.dumps({'view':i,'reason':reason,'chosen':ang,'scores':scores,'observedOnly':{f'obs-{j:02}.json':sha(d/f'obs-{j:02}.json')for j in range(i)},'timestampNs':time.time_ns()},indent=1))
  subprocess.run([sys.executable,str(D/'capture.py'),arm,str(i),str(ang[0]),str(ang[1])],check=True)
  q=json.loads((d/f'obs-{i:02}.json').read_text());assert q['angle']==ang and q['view']==i
  obs.append(q)
 data={'markers':roster,'size':SIZE,'scale':SC,'views':obs,'totalAcquisitionWallSeconds':time.perf_counter()-tim,'scope':'8 acquired actual known-source visible-marker oracle cameras; selection uses observed binary marker visibility only'}
 (d/'observations.json').write_text(json.dumps(data,indent=1));q=fit(data);q['acquisitionWallSeconds']=data['totalAcquisitionWallSeconds'];(D/f'candidate/{arm}.json').write_text(json.dumps(q,indent=1,allow_nan=False));print(arm,'accepted',len(q['accepted']),len(roster),'wall',data['totalAcquisitionWallSeconds'],flush=True)
 if arm=='M':
  files=[D/'train/roster.json',D/'candidate/M.json',*sorted(d.glob('*'))]
  assert not (D/'train/H').exists()
  (D/'mixed-freeze-before-baseline.json').write_text(json.dumps({'timestampNs':time.time_ns(),'HNotAcquired':True,'files':{str(p.relative_to(D)):sha(p)for p in files}},indent=1))
if __name__=='__main__':main(sys.argv[1])
