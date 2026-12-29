"""Private post-fit evaluator preparation and ordinary actual native export. No donor array read during fit."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_PRIOR_GARMENT_STUDY}')
sys.path.insert(0,str(BASE));from e27_roster import HELD,NAMES
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Reuse old exact native full8 exporter; only patch target name, asset label, new context roster, fresh clip roster and path.
src=BASE/'export_native.py';raw=src.read_bytes();assert hashlib.sha256(raw).hexdigest()=='a4199619c0af5e10e7b56fb6c6f452d98e8abadbd76c1d980d3a2d8e43af3229'
text=raw.decode();text=text.replace("'Skirt'","'StockingBand'");text=text.replace('Animake actual Q9/e24 native skirt periodic chart','Animake Q9/e27 actual native tight stocking band diagnostic')
env={'__name__':'frozen_e24_export_reuse','__file__':str(src)};exec(compile(text,str(src),'exec'),env)
env.update(D=D,CLIPS=HELD,NAMES=NAMES,COLORS=[[.28,.59,.77,1],[.46,.52,.62,1],[.76,.65,.57,1],[.54,.63,.76,1],[.37,.40,.46,1],[.65,.64,.68,1]])
export=env['export']
def prepare_eval():
 assert (D/'fit-freeze.sha256').is_file() # true source evaluator target opened only after fit was sealed.
 a=np.load(BASE/'private-native-source.npz');d=np.load(D/'private-fit-input.npz');m=np.load(D/'private-evaluator-band-map.npz');assert np.array_equal(m['body_ids'],d['ids'])
 bi=d['ids'];si=m['sock_ids'];fi=d['face_ids'];fm=dict(zip(m['body_face_ids'],m['sock_face_ids']));st=np.array([fm[i]for i in fi]);mp=np.full(len(a['Socks_P']),-1,int);mp[si]=np.arange(len(si));mapped=mp[a['Socks_F'][st]]
 assert all(any(np.array_equal(f,np.roll(g,j))for j in range(3))for f,g in zip(d['F'],mapped))
 q={k:a[k]for k in ('bones','bind','parent')};q['StockingBand_P']=a['Socks_P'][si];q['StockingBand_F']=d['F'];q['StockingBand_UV']=d['UV'];q['StockingBand_N']=a['SiroinoSotai_PC_N'][fi];q['StockingBand_J']=a['Socks_J'][si];q['StockingBand_W']=a['Socks_W'][si]
 # Actual target's original physical skin topology exactly the known body band, but target source UV deliberately not reused in diagnostic.
 ct=np.setdiff1d(np.arange(len(a['Socks_F'])),st);ci=np.unique(a['Socks_F'][ct]);q['SockContext_P']=a['Socks_P'][ci];q['SockContext_F']=np.searchsorted(ci,a['Socks_F'][ct]);q['SockContext_UV']=a['Socks_UV'][ct];q['SockContext_N']=a['Socks_N'][ct];q['SockContext_J']=a['Socks_J'][ci];q['SockContext_W']=a['Socks_W'][ci]
 for n in NAMES[2:]:
  for k in ('P','F','UV','N','J','W'):q[n+'_'+k]=a[n+'_'+k]
 # Original physical attachment face-pair IDs. Both closed cut boundaries must attach to native outside faces.
 import collections
 E=collections.defaultdict(list)
 for i,f in enumerate(a['Socks_F']):
  for u,v in zip(f,np.roll(f,-1)):E[tuple(sorted((int(u),int(v))))].append(i)
 stmap={int(j):i for i,j in enumerate(st)};ctmap={int(j):i for i,j in enumerate(ct)};seam=[]
 for ed,ids in E.items():
  if len(ids)!=2:continue
  b=[i for i in ids if i in stmap];c=[i for i in ids if i in ctmap]
  if len(b)==len(c)==1:seam.append((stmap[b[0]],ctmap[c[0]]))
 assert len(seam)==35
 np.savez_compressed(D/'private-eval-context.npz',**q);np.savez_compressed(D/'private-eval-map.npz',source_band_V=si,source_band_F=st,source_context_V=ci,source_context_F=ct,seam=np.array(seam))
 return q
def expected(a,d,k):
 q=dict(a)
 if k!='source':q['StockingBand_P']=np.load(D/f'private-{k}.npz')['P'];q['StockingBand_J']=d['J'];q['StockingBand_W']=d['W']
 return q
def main():
 (D/'private').mkdir(exist_ok=True,mode=0o700);a=prepare_eval();d=np.load(D/'private-fit-input.npz');out=[]
 for k in ('source','A','B'):
  q=expected(a,d,k);out.append(export(k,q,q['StockingBand_P']))
 (D/'export-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
