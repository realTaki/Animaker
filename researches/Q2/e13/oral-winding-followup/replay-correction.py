"""Replay cap-only follow-up after existing e13 primary replay. No primary overwrite."""
from pathlib import Path
import hashlib,os,sys,argparse,shutil,subprocess,json
P=argparse.ArgumentParser();P.add_argument('--repo',type=Path,required=True);P.add_argument('--primary-run',type=Path,required=True);P.add_argument('--primary-source',type=Path,default=Path(__file__).resolve().parent.parent);P.add_argument('--prior-r3',type=Path,required=True);P.add_argument('--historical-a',type=Path,required=True);P.add_argument('--check-only',action='store_true');args=P.parse_args()
S=Path(__file__).resolve().parent;src=args.primary_source.resolve();prior=args.primary_run.resolve();repo=args.repo.resolve();r3=args.prior_r3.resolve();a=args.historical_a.resolve()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(p,h):assert p.is_file() and sha(p)==h,(p,h)
check(src/'anatomy.py','1895a6a7bdd68b2b4099472b50709f30a8f8f096eaa3e2353b682cb94b8128dd')
check(prior/'B-modular-bare.glb','5d2194ba3e235759cd160bf95c5d1cf03f1a4d6d9d6746198646db43b24b4610')
check(prior/'Aplus.glb','a4bf2adc0c1a60b170662bfded18253154a91bb38e3fbf0a91707e722af303ba')
check(r3/'native-complete-head.glb','8b5215bf51d5339b953f0c3cfb18967c289df828c81cb9e21ef8aa1dae9835fe')
check(r3/'complete.npz','519d86c74f74f4560f26ef82a3989b44098956062b4ac56fed8ded8dddc4a15c')
check(a,'bb2fb4fe3984f2419f7bbef62568c39b30a0d54bcc6c86a0d5d8a37462eb4de2')
check(repo/'tasks/willow/studies/semantic-face-patch/planar_surface_cut.py','a01db9384fccc52a8db23e40d8b1b50587bf7095f1ba55006697987da4d7dbb6')
check(repo/'base/qa/strict_crossing_gate.py','21ffac1bfb38eb94ba8c066911c193da1b5b05a8484c00a01f5659f9583031e8')
print('Exact existing primary actual assets and unchanged deps verified.')
if args.check_only:raise SystemExit(0)
dst=prior/'oral-winding-followup';dst.mkdir();assert not any(dst.iterdir())
for f in ['anatomy.py','glb_io.py','pack.py','a-plus.py','quick-audit.py','actual-audit.py']:shutil.copy2(src/f,dst/f)
shutil.copy2(S/'winding-readback.py',dst/'winding-readback.py')
p=dst/'anatomy.py';s=p.read_text();old='F.extend([[top,i,j],[bottom,(rings-1)*n+j,(rings-1)*n+i]])';new='F.extend([[top,j,i],[bottom,(rings-1)*n+i,(rings-1)*n+j]])';assert s.count(old)==1;p.write_text(s.replace(old,new))
env={**os.environ,'E13_REPO':str(repo),'E13_R3':str(r3),'E13_A_GLB':str(a),'OPENBLAS_NUM_THREADS':'1'}
def run(*args):subprocess.run(args,cwd=dst,env=env,check=True)
for f in ['anatomy.py','quick-audit.py','pack.py','a-plus.py','winding-readback.py']:run(sys.executable,f)
check(dst/'B-modular-bare.glb','7912245860f82e8e53606cd9d1b0dca237e905ebdca4b8eb59a8d230bf3080a8')
check(dst/'Aplus.glb','c585e052317ab785e59d3c160040d5f705da32b357ecd49c230721d67c3bff70')
check(dst/'winding-readback.json','7a2a0c6d1ffa81ffc51e6e213be625d3adcb34e885bbde44534748981e027c91')
for arm in ['B','A']:run(sys.executable,'actual-audit.py',arm)
for f in ['B-decoded-physical.json','Aplus-decoded-physical.json']:
 old=json.loads((prior/f).read_text());new=json.loads((dst/f).read_text())
 assert {k:v for k,v in old.items()if k!='sha'}=={k:v for k,v in new.items()if k!='sha'},f
print('Cap-only follow-up: identical original position/pose crossing conclusions, independently correct oral winding.')
