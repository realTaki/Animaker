"""Download only the pinned CPU-stage external sources and six official test assets, verifying each digest."""
import argparse,hashlib,pathlib,urllib.request,tempfile
ROOT=pathlib.Path(__file__).resolve().parent
def main():
 a=argparse.ArgumentParser();a.add_argument('--external',type=pathlib.Path,required=True);p=a.parse_args()
 for rec in (ROOT/'prereg.sha256').read_text().splitlines():
  digest,name=rec.split(maxsplit=1)
  if not name.startswith('external/'):continue
  sub=name.removeprefix('external/');dst=p.external/sub
  if dst.is_file():
   if hashlib.sha256(dst.read_bytes()).hexdigest()!=digest:raise ValueError('digest mismatch: '+sub)
   continue
  if sub.startswith('charm/'):
   url='https://raw.githubusercontent.com/hyz317/CHARM/f0f2a9370c5302b5bcb3839938cf0f996696a6d8/'+sub.removeprefix('charm/')
  elif sub.startswith('hairdeck/'):
   url='https://raw.githubusercontent.com/hyz317/HairDeck/2f954d5cc13185709af45dfa0940d4b9310b838c/'+sub.removeprefix('hairdeck/')
  else:
   url='https://huggingface.co/hyz317/HairDeck/resolve/129ad77fba42edfb79a59246f43b11d3fc64c6d1/'+sub
  dst.parent.mkdir(parents=True,exist_ok=True)
  with urllib.request.urlopen(url,timeout=90) as r:blob=r.read()
  if hashlib.sha256(blob).hexdigest()!=digest:raise ValueError('digest mismatch: '+sub)
  dst.write_bytes(blob)
  print(sub,len(blob),digest)
if __name__=='__main__':main()
