"""Fixed original source observed-guide pairing. Only explicit common input, never native evaluator rows."""
from pathlib import Path
import sys,json,hashlib,numpy as np
from measure import known,support,interp,timed

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 common,expected,arm,output=Path(sys.argv[1]),sys.argv[2],sys.argv[3],Path(sys.argv[4]);assert sha(common)==expected and arm in 'AB' and not output.exists();d=np.load(common);assert set(d.files)=={'C','t','rails','rail_length_m'};C,t,rails=[d[k]for k in ('C','t','rails')]
 def method():
  rows,tr,_,_,base=known(C,t,rails);valid=np.ones(len(rows),bool);s=np.column_stack([tr,tr]);xyz=base
  if arm=='B':
   h,actual_rows,s,valid=support(C,t,rails);assert np.array_equal(actual_rows,rows)
   if not h['joint_monotonic_order_supported']:valid[:]=False
   xyz=np.full((len(rows),2,3),np.nan);s[~valid]=np.nan
   for k,p in enumerate(rails):xyz[valid,k]=interp(p,s[valid,k])
  anchors=rails[:,[0,-1]].transpose(1,0,2);return rows,valid,s,xyz,anchors
 (rows,valid,s,xyz,anchors),tm=timed(method);assert np.all(np.isfinite(xyz[valid])) and np.all(np.isnan(xyz[~valid])) and np.all(np.isnan(s[~valid]))
 np.savez_compressed(output,rows=rows,valid=valid,s=s,xyz=xyz,endpoints=anchors);r={'arm':arm,'common_sha256':expected,'output_sha256':sha(output),'interior_queries':len(rows),'valid':int(valid.sum()),'method_timing':tm,'native_evaluator_rows_read':False};output.with_suffix('.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
if __name__=='__main__':main()
