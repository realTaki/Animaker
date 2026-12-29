"""Known observed common rails via exact upstream geo.sheet, then actual stock sweep and matched upstream geometry only."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,time,hashlib,subprocess
from pathlib import Path
D0=Path(__file__).resolve().parent;U=Path(sys.argv[1]);SW=Path(sys.argv[2]);sys.path.insert(0,str(U/'scripts'));os.environ['HAIR_PROJECT']=str(D0/'fit-input')
from base import *
import geo,field
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def main():
 st=time.monotonic();f=field.Field();record={'field_input_sha':sha(D0/'field-receipt-private.json'),'raw_lift':[],'along':[],'actual_sheet_calls':0,'old_sweep_calls':0}
 old_lift=f.lift;old_along=f.along
 def lift(*a,**kw):
  try:z=old_lift(*a,**kw)
  except ValueError as e:
   record['raw_lift'].append({'failure':str(e),'missing_fraction':float(f.miss)});raise
  record['raw_lift'].append({'raw_qualified_fraction':float(1-f.miss),'points':len(z)})
  if f.miss>.20:raise ValueError('locked raw rail support below 80%')
  return z
 def along(*a,**kw):
  z=old_along(*a,**kw);record['along'].append({'qualified_fraction':float(np.isfinite(z).mean()),'samples':len(z)});return z
 f.lift=lift;f.along=along
 # Read exact observed/lifted rail local arrays from original function return event, not geometry modification.
 captured={}
 def tr(fr,event,arg):
  if fr.f_code is geo.sheet.__code__ and event=='return':
   if arg is not None:
    for k in ['A','B','za','zb','a','b','W']:
     captured[k]=np.array(fr.f_locals[k]).copy()
  return tr
 sys.settrace(tr)
 try:
  record['actual_sheet_calls']+=1;k=geo.sheet(f,'tail',rows=30,cols=6)
 except ValueError as e:
  sys.settrace(None);record['status']='prefit STOP: '+str(e);record['seconds']=time.monotonic()-st;save(D0/'sheet-fit-receipt-private.json',record);print(record,flush=True);return 2
 finally:sys.settrace(None)
 record['upstream_sheet_wall_seconds']=time.monotonic()-st;A,B=captured['A'],captured['B'];assert A.shape==B.shape==(30,3) and np.isfinite(A).all()and np.isfinite(B).all();assert len(record['raw_lift'])==2 and all(q['raw_qualified_fraction']>=.8 for q in record['raw_lift'])
 normal=geo.cam(geo.SHEET['tail'][0])[3];save(D0/'common-rails-private.json',{'rails':np.stack([A,B],1).tolist(),'normal':normal.tolist()})
 # B exact original two grids. Same closed 10-point ring conversion and fixed cap ends.
 t=time.monotonic();FG,BG=np.asarray(k.F),np.asarray(k.B);assert FG.shape==BG.shape==(30,6,3)
 rings=[]
 for a,b in zip(FG[:-1],BG[:-1]):
  rings.append(np.vstack([(a[0]+b[0])/2,a[1:5],(a[-1]+b[-1])/2,b[1:5][::-1]]))
 rings=np.asarray(rings);assert rings.shape==(29,10,3);root=rings[0].mean(0);tip=np.r_[FG[-1],BG[-1]].reshape(12,3).mean(0)
 P=np.vstack([rings.reshape(-1,3),root,tip]);F=[]
 for i in range(28):
  for j in range(10):
   a=i*10+j;b=i*10+(j+1)%10;c=a+10;d=b+10;F.extend([[a,b,c],[b,d,c]])
 for j in range(10):
  F.extend([[290,(j+1)%10,j],[291,280+j,280+(j+1)%10]])
 F=np.asarray(F,int)
 # Closed global orientation by signed volume; no local shape repair.
 vol=np.einsum('ij,ij->i',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()/6
 if vol<0:F=F[:,[0,2,1]]
 uv=np.vstack([np.c_[np.tile(np.arange(10)/10,29),np.repeat(np.arange(29)/28,10)],[[.5,0],[.5,1]]])
 assert len(P)==292 and len(F)==580 and np.isfinite(P).all();np.savez_compressed(D0/'B-geometry-private.npz',P=P,F=F,UV=uv)
 np.savez_compressed(D0/'upstream-sheet-private.npz',F=FG,B=BG,guideA=A,guideB=B)
 record['B_closure_seconds']=time.monotonic()-t;record['B_geometry_sha']=sha(D0/'B-geometry-private.npz');record['actual_upstream_grids_sha']=sha(D0/'upstream-sheet-private.npz')
 t=time.monotonic();record['old_sweep_calls']+=1
 subprocess.run(['node',str(D0/'stock-sweep.mjs'),str(SW),str(D0/'common-rails-private.json'),str(D0/'stock-sweep-private.json')],check=True)
 d=json.load(open(D0/'stock-sweep-private.json'));P=np.asarray(d['vertices']);F=np.asarray(d['indices'],int).reshape(-1,3);uv=np.asarray(d['uv']).reshape(-1,2);assert P.shape==(292,3) and F.shape==(580,3) and uv.shape==(292,2)
 np.savez_compressed(D0/'A-geometry-private.npz',P=P,F=F,UV=uv)
 record['A_sweep_seconds']=time.monotonic()-t;record['A_geometry_sha']=sha(D0/'A-geometry-private.npz');record['same_common_rail_controls_sha']=sha(D0/'common-rails-private.json');record['actual_controls']=30;record['status']='Both actual candidates constructed once; no held';save(D0/'sheet-fit-receipt-private.json',record);print(record,flush=True);return 0
if __name__=='__main__':sys.exit(main())
