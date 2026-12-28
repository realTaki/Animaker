from common import *
import argparse
def main():
 a=argparse.ArgumentParser();a.add_argument('--source',required=True,type=Path);a.add_argument('--out',required=True,type=Path);args=a.parse_args();j,b,h=glb(args.source);c=dict(P,nodeNames=[[i,n.get('name','')]for i,n in enumerate(j['nodes'])if 'mesh'in n]);raw=base64.b64encode(args.source.read_bytes()).decode()
 args.out.write_text('<!doctype html><meta charset="utf-8"><title>LOADING</title><style>body{margin:0;background:#111}canvas{display:block}</style><body><script id="a" type="application/octet-stream">'+raw+'</script><script id="config" type="application/json">'+json.dumps(c,separators=(',',':'))+'</script><script>'+(D/'viewer.js').read_text()+'</script>')
if __name__=='__main__':main()
