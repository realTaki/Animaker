"""Sanitized fit inputs from actual known attachment borders and visible quantized source marks."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from source_native import read
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 donor=Path(sys.argv[1]);out,rig,stats,data=read(donor);g=out['C_armcover']
 src=np.load(D/'private-patch-grid.npz');grid=np.searchsorted(g['ids'],src['grid']);assert np.array_equal(g['ids'][grid],src['grid'])
 pg=g['P'][grid];A=np.load(D/'private-observed-rails.npz');assert A['eligible'].all()
 original_face=np.repeat(np.arange(len(data['C_armcover']['F'])),[len(q)-2 for q in data['C_armcover']['F']]);selected=np.isin(original_face[g['source_tri_ids']],src['source_faces']);assert selected.sum()==448
 # Body/context and exact evaluator source stored separate; fitting reads only these 4 boundary arrays + estimated visible guide.
 p=D/'private';p.mkdir(mode=0o700,exist_ok=True)
 np.savez_compressed(p/'fit-input.npz',left=pg[:,0],right=pg[:,-1],end0=pg[0],end1=pg[-1],observed_middle=A['estimated'][:,1])
 allsrc={'grid':grid,'selected':selected,'bones':rig[0],'bind':rig[1],'parent':rig[2]}
 for name,x in out.items():
  for k,v in x.items():allsrc[name+'_'+k]=v
 np.savez_compressed(p/'native-evaluator-source.npz',**allsrc)
 q={'input_scope':'Actual exact fixed neighboring attachments: 60 unique original source vertices; mid estimate from actual eligible visible quantized 2D markers, original interior P only evaluator file. Both arms use same known exact boundary; B only extra guide. No source interior arrays in fit input.','fit_input_sha256':sha(p/'fit-input.npz'),'native_evaluator_source_sha256':sha(p/'native-evaluator-source.npz'),'source':stats,'native_selected_grid':[15,17],'selected_T':int(selected.sum()),'unobserved_interior_nodes':13*14,'independent_middle_nodes':13,'all_visible_marks_added_middle':sum(len(r['manual_oracle_visible_2D_marks'])for r in json.load(open(D/'visibility-qualification.json'))['observed']if r['rail']=='middle')}
 (D/'prepare-receipt.json').write_text(json.dumps(q,indent=2)+'\n')
if __name__=='__main__':main()
