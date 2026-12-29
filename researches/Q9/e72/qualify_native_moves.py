from qualify_interval import *
from native_moves import parts_from_moves
def main():
 g=PosedGLB(SRC);t=time.monotonic();rows=[]
 for ph in [.2,.5,.8]:
    ts=float(np.float32(ph*g.clip_length(CLIP)));m=g._at_time(CLIP,ts);a=g.parts(clip=CLIP,time=ts);b=parts_from_moves(g,m)
    assert len(a)==34==len(b);assert all(x.name==y.name and np.array_equal(x.triangles,y.triangles)and np.array_equal(x.points,y.points) for x,y in zip(a,b));rows.append({'historical_dev_phase':ph,'actual_all_native_parts':len(a),'raw_native_rows':sum(len(x.points)for x in a),'all_P_and_I_exact':True})
 (D/'source-native-moves-qualification.json').write_text(json.dumps({'source_only':True,'rows':rows,'elapsed_s':time.monotonic()-t},indent=2)+'\n')
if __name__=='__main__':main()
