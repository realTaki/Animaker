"""Materialize only explicit external path placeholders in a historical JSON capture config.
Use a new named file in the isolated external replay workspace, not the archived evidence.
"""
from pathlib import Path
import argparse,json,os,re
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source_config',type=Path);p.add_argument('new_config',type=Path)
a=p.parse_args()
s=a.source_config.read_text()
pattern=r"\$\{((?:ANIMAKE_[A-Z0-9_]+)|BROWSER_WORK_DIR)\}"
keys=set(re.findall(pattern,s))
def expand(v):
    if isinstance(v,list):return [expand(x) for x in v]
    if isinstance(v,dict):return {k:expand(x) for k,x in v.items()}
    if isinstance(v,str):
        def repl(m):
            key=m.group(1);root=Path(os.environ[key])
            if not root.is_absolute():raise ValueError(f"{key} requires an absolute external path")
            return os.fspath(root)
        return re.sub(pattern,repl,v)
    return v
value=expand(json.loads(s))
with a.new_config.open('x') as f:json.dump(value,f,indent=2);f.write('\n')
print('Resolved explicit config path variables:',', '.join(sorted(keys)))
