"""Serialization-only adapter for frozen qualify.py. No score/gate arithmetic change."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import qualify as q
H=Path(__file__).resolve().parent
orig=json.dumps
def scalar(x):
 if isinstance(x,np.generic):return x.item()
 raise TypeError(f'Unsupported serialization type {type(x)}')
def dumps(*a,**kw):
 kw.setdefault('default',scalar);return orig(*a,**kw)
json.dumps=dumps
p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();q.qualify(a.image,a.out)
