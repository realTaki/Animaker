"""Use existing Q3/e60 native importer; raw Akane remains private."""
import os, sys, hashlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[2]
for sub in ['researches/Q3/e47/deps','researches/Q9/e98','base/qa','researches/Q3/e60']:
    sys.path.insert(0,str(root/sub))
import source
from donor_probe import components
def read(path):
    rb=Path(path).read_bytes()
    assert hashlib.sha256(rb).hexdigest()=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
    source.raw=lambda:rb
    return source.load()[0]
def inventory(sel):
    P,F,T,_=sel['Hair_back']
    return components(P,F,True)
if __name__=='__main__':
    sel=read(sys.argv[1])
    for c in inventory(sel):
        print(c['root'],c['tri'],c['boundaryEdges'],c['mid'],np.round(np.ptp(c['bounds'],axis=0),3))
