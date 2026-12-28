"""Verify ordinary GLB geometries and re-evaluate actual decoded poses."""
from pathlib import Path
import argparse,json,shutil
from types import SimpleNamespace
import numpy as np
from study import GLB,sha,save,SIDES,eval_
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--qa',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);a=p.parse_args();d=a.out
original=GLB(a.baseline);fr=json.loads((d/'freeze.json').read_text());raw=np.load(d/'private-pose-audit.npz');decoded={k:raw[k] for k in raw.files};ar={k:GLB(d/f'{k}.glb') for k in 'AB'};rows=[]
for arm,g in ar.items():
 assert g.b[:original.old]==original.b
 assert g.j['animations'][:-1]==original.j['animations']
 assert g.j['materials']==original.j['materials'] and g.j['images']==original.j['images'] and g.j['skins']==original.j['skins']
 changed={i for ids in SIDES for i in [ids[1],ids[2],*ids[4:]]}
 for i,n in enumerate(original.j['nodes']):
  if i not in changed and i not in [58,71]:
   assert g.j['nodes'][i]==n
   if 'mesh' in n:assert g.j['meshes'][n['mesh']]==original.j['meshes'][n['mesh']]
 for side,ids in enumerate(SIDES):
  _,up,lo,op,water,l1,l2,l3,lash=ids;F=raw[f'F{side}'];data=raw[f'{arm}{side}'];parts=fr['split'][side]['triangles'];seamgap=0
  if arm=='A':
   q,f=g.data(lash);assert np.array_equal(F,f)
  else:
   q=np.zeros_like(data);visited=np.zeros(len(q[0]),bool);start=0
   for ni,count in zip(fr['split'][side]['B_nodes'],parts):
    z=F[start:start+count];vi=np.unique(z);k,f=g.data(ni);assert np.array_equal(np.searchsorted(vi,z),f)
    shared=visited[vi]
    if shared.any():seamgap=max(seamgap,float(np.linalg.norm(q[:,vi[shared]]-k[:,shared],axis=2).max()))
    q[:,vi]=k;visited[vi]=True;start+=count
   assert visited.all() and seamgap==0
  err=float(np.max(np.abs(q-data)));assert err<7e-8
  decoded[f'{arm}{side}']=q
  for ni in [up,lo,op,water,l1,l2,l3]:
   k,f=g.data(ni)
   if ni==op:k=np.repeat(k,5,axis=0)
   assert np.array_equal(f,raw[f'commonF{ni}'])
   assert np.max(np.abs(k-raw[f'common{ni}']))<7e-8
   if arm=='B':assert np.array_equal(k,decoded[f'common{ni}'])
   decoded[f'common{ni}']=k
  rows.append({'arm':arm,'eye_side_index':side,'max_abs_difference_to_build_m':err,'separately_indexed_root_gap_mm':seamgap*1000})
 # Actual decoded old baseline morph coordinates match original accessor via same original common parts.
save(d/'readback.json',{'candidate_A_sha':fr['A_sha'],'candidate_B_sha':fr['B_sha'],'unchanged_original_bin_prefix_materials_skins_images_and_29_clips':True,'same_actual_common_pose_arrays':True,'rows':rows})
print((d/'readback.json').read_text())
# Same preregistered metrics on decoded arrays rather than preexport doubles.
actual=d/'decoded';actual.mkdir(exist_ok=True)
np.savez_compressed(actual/'private-pose-audit.npz',**decoded)
f2=fr.copy();f2['geometry_sha']=sha(actual/'private-pose-audit.npz');f2['preexport_freeze_sha']=sha(d/'freeze.json');f2['actual_readback_sha']=sha(d/'readback.json')
save(actual/'freeze.json',f2)
for arm in 'AB':
 dest=actual/f'{arm}.glb'
 if not dest.exists():dest.symlink_to((d/f'{arm}.glb').resolve())
eval_(SimpleNamespace(qa=a.qa,out=actual))
