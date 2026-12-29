"""Standalone one output from exact common rail-only packet, no true native guide path."""
from pathlib import Path
import sys,json,hashlib,numpy as np
from unknown_ops import predict,timed

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=Path(sys.argv[1]);expected=sys.argv[2];arm=sys.argv[3];out=Path(sys.argv[4]);assert sha(p)==expected and not out.exists() and arm in ('A','B');d=np.load(p);assert set(d.files)=={'rails','rail_length_m'};rails=d['rails'];z,t=timed(lambda:predict(rails,arm));np.savez_compressed(out,pair=z['pair'],s=z['s'],C=z['C'],valid=np.array(z['valid'],bool));receipt={'arm':arm,'common_input_sha256':expected,'prediction_sha256':sha(out),'true_native_C_or_pairs_read':False,'complete41':z['valid'],'trajectory':z['trajectory'],'abstain_reason':z['abstain_reason'],'actual_timing':t};out.with_suffix('.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
