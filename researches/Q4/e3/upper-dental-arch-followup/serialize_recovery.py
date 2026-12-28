"""Post-freeze evaluator output serialization repair only; all science code unchanged."""
import json,numpy as np
from pathlib import Path
import evaluate
def scalar(x):
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x).__name__)
def dump(path,v):Path(path).write_text(json.dumps(v,indent=2,allow_nan=False,default=scalar)+'\n')
evaluate.dump=dump
if __name__=='__main__':evaluate.main()
