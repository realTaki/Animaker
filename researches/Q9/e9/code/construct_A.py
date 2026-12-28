"""Existing actual hand implicit surface, same source constrained QEM implementation and fixed 130-edge rim."""
import json,sys
from pathlib import Path
import numpy as np
from prepare import import_module,sha,boundary
R=Path(__file__).resolve().parent
def main():
 p=json.load(open(R/'prospective-plan.json'));src=Path(sys.argv[1]);assert sha(src)==p['actualInputs']['existingConstrainedQEMImplementationSHA256'];M=import_module('shared_qem',src);D=np.load(R/'source'/'hand-private.npz');P,F,C=D['P'],D['I'],D['cuff'];V,T,ids,old,mp,hist,diag=M.qem(P,F,set(C.tolist()),3750)
 rem=mp[C];assert np.array_equal(V[rem],P[C]);cuff,=boundary(T);assert set(cuff)==set(rem)
 assert diag['reachedBudget'] and len(V)==1941 and len(T)==3750
 out=R/'candidate';out.mkdir(exist_ok=True);np.savez_compressed(out/'A-physical-private.npz',P=V,I=T,cuff=rem)
 (out/'A-build.json').write_text(json.dumps(dict(sourceMethod='Actual existing implicit carved hand, exact positional weld, shared QEM with actual open source boundary locked',actualV=len(V),actualT=len(T),actualCuff=len(cuff),exactSourceCuff=True,optimizer=diag,geometrySHA256=sha(out/'A-physical-private.npz')),indent=2));print(diag)
if __name__=='__main__':main()
