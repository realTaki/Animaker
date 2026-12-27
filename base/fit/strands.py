"""Convert tracked tuft landmarks to head-relative signed mesh-handle offsets.
Source and target annotations share the crown/chin aligned head scale. Hidden
tips are left unconstrained, not mapped to the origin. Pitch and both holdout
stations must be evaluated by rendering the physical locks, not by fitting them.
"""
from pathlib import Path
import json,sys,numpy as np
def compile_stations(studies,pixels,config):
 out=[]
 for row in studies['stations']:
  nominal=row['guideYaw'];a=config['cameraYaw'][str(nominal)];p=pixels[str(a)]
  scale=(p['chin'][1]-p['crown'][1])/studies['height']*config['mmPerPixel']
  def vector(pair):
   if a==0 or not pair:return [0.,0.]
   v=(np.array(pair[1])-pair[0])*[scale,-scale]
   return np.round(v,3).tolist()
  out.append(dict(yaw=a,tips=[vector(t[0])+vector(t[1]) for t in row['leaves']],roots=np.round(np.array(row.get('rootEdgesPx',[[0,0] for _ in row['leaves']]))*scale,3).tolist(),side=vector(row['farLock'])+vector(row['nearLock']),edges=np.round(np.array(row.get('edgePairsPx',[[0,0,0,0] for _ in row['leaves']]))*scale,3).tolist()))
 return out
if __name__=='__main__':
 rd=lambda p:json.loads(Path(p).read_text());Path(sys.argv[4]).write_text(json.dumps(compile_stations(*(rd(a) for a in sys.argv[1:4])),separators=(',',':'))+'\n')
