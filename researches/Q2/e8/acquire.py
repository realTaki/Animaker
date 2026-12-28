import hashlib,json,urllib.request,concurrent.futures, pathlib,os
root=pathlib.Path(__file__).resolve().parent
commit='69a73d4e70c0daacdb2af9e71cc8e52260868781'; hf='8d61589a34a9d2edbaf29a36bf280421f3aab632'; glr='e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a'
def get(url):
 with urllib.request.urlopen(url,timeout=45) as r:return r.read()
tree=json.loads(get(f'https://api.github.com/repos/google/GNM/git/trees/{commit}?recursive=1'))['tree']
paths={x['path']:x for x in tree if x['type']=='blob' and (x['path'] in ('LICENSE','README.md','pyproject.toml','gnm/gnm_specs.py','gnm/shape/README_HEAD.md') or x['path'].startswith('gnm/shape/') and (x['path'].endswith('.py') and '_test' not in x['path'] and (x['path'].count('/')==2 or x['path'].startswith(('gnm/shape/data/versions/','gnm/shape/fitting_utils/','gnm/shape/oss_data_loaders/'))) or x['path']=='gnm/shape/data/landmarks/head_sparse_68.txt' or x['path']=='gnm/shape/data/__init__.py'))}
def source(pair):
 path,x=pair; b=get(f'https://raw.githubusercontent.com/google/GNM/{commit}/{path}')
 assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==x['sha'];dest=root/'upstream'/path;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
 return [path,x['sha'],hashlib.sha256(b).hexdigest(),len(b)]
def model(url,dest,sha):
 dest=root/'weights'/dest
 if not dest.exists():
  with urllib.request.urlopen(url,timeout=70) as r,dest.with_suffix('.part').open('wb') as o:
   while chunk:=r.read(1024*1024):o.write(chunk)
  dest.with_suffix('.part').replace(dest)
 digest=hashlib.sha256(dest.read_bytes()).hexdigest();assert sha is None or digest==sha
 return [dest.name,digest,dest.stat().st_size]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
 jobs=[ex.submit(source,pair) for pair in paths.items()]
 jobs += [ex.submit(model,f'https://huggingface.co/google/gnm-v4/resolve/{hf}/v4_0/gnm_head.npz','gnm_head.npz','89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44'),ex.submit(model,f'https://huggingface.co/google/glr-v4/resolve/{glr}/v4_0/tflite/glr_head_small/model.tflite','glr_head_small.tflite','3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174'),ex.submit(model,f'https://huggingface.co/google/glr-v4/resolve/{glr}/v4_0/tflite/glr_head_small/metadata.json','glr_metadata.json',None)]
 result=[x.result() for x in jobs]
(root/'acquisition.json').write_text(json.dumps({'gnmCommit':commit,'shapeRepoCommit':hf,'glrRepoCommit':glr,'files':result},indent=2)+'\n')
print('Acquired',len(result),'official exact files, bytes',sum(x[-1] for x in result))
