"""Reporting-only localized physical witness description, no candidate or gates changed."""
from qualify import *
from export_native import NAME
from evaluate import ar
def main():
 s=Source();g={a:PosedGLB(D/f'private-{a}.glb')for a in 'AB'};r=json.loads((D/'private-held-pair-ids.json').read_text())[0];novel=sorted(set(map(tuple,r['B']))-set(map(tuple,r['A'])));fs=sorted(set(r['B_lt25_faces'])-set(r['A_lt25_faces']));p={a:g[a].parts(clip=NAME,time=.19*s.duration)[0].points[s.ix]for a in 'AB'};p0=s.P
 n={a:np.cross(P[s.F][:,1]-P[s.F][:,0],P[s.F][:,2]-P[s.F][:,0])for a,P in p.items()};dot=(n['A']*n['B']).sum(1);turned=np.flatnonzero((dot<=0)&(s.hw[s.ix]>0)[s.F].any(1)).tolist()
 hw=s.hw[s.ix];w=s.world;axisU=(p0-s.origin)@s.axis/s.length
 data=[]
 for k in sorted(set(fs+turned+[f for t in novel for f in t])):
   vert=s.F[k];data.append({'face_id':int(k),'classes':[x for x,yes in [('new_proper_pair_member',any(k in f for f in novel)),('new_area_lt25',k in fs),('turn_gt90',k in turned)]if yes],'source_mean_axial_u':float(axisU[vert].mean()),'source_min_max_axial_u':[float(axisU[vert].min()),float(axisU[vert].max())],'source_helper_weights_min_max':[float(hw[vert].min()),float(hw[vert].max())],'A_area_ratio':float(ar(p['A'],s.F[[k]])[0]/ar(p0,s.F[[k]])[0]),'B_area_ratio':float(ar(p['B'],s.F[[k]])[0]/ar(p0,s.F[[k]])[0])})
 out={'scope':'diagnostic fixed source first held high twist .19; same exact novel pair and new small facet IDs recur .34/.48; no new fit','novel_pair_ids':novel,'new_area_lt25_face_ids':fs,'affected_turn_gt90_ids':turned,'source_face_relative_anatomical_support':data}
 (D/'mechanism-diagnostic.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
