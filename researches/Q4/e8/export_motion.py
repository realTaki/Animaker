from native_glb import *
from render_actual import CFG
import argparse
def main():
 ap=argparse.ArgumentParser()
 for n in ['asset','predictions','truth','out']:ap.add_argument('--'+n,type=Path,required=True)
 a=ap.parse_args();assert SHA(a.asset)==CFG['source_sha256'];a.out.mkdir(exist_ok=False);g=GLB(a.asset)
 p=json.loads((a.predictions/'freeze.json').read_text());truth=json.loads((a.truth/'receipt.json').read_text());assert p['observations_sha256']==truth['observation_receipt_sha256'];T={r['id']:r for r in truth['rows']}
 R={}
 for row in p['rows']:
  t=T[row['id']];assert row['yaw']==t['yaw'] and row['frame']==t['frame'] and row['image_sha256']==t['source_rgb_sha256']
  for arm in ['T','A','B','C']:
   name='Q4e8_'+arm+'_'+row['sequence']
   v={side:t[side]if arm=='T'else row['export_controls'][arm][side]for side in ['L','R']}
   R.setdefault(name,[]).append({**v,'yaw':row['yaw'],'id':row['id'],'frame':row['frame']})
 z=export_control_clips(g,R,a.out/'all-actual-motion.glb');z['predictions_freeze_sha256']=SHA(a.predictions/'freeze.json');z['source_truth_receipt_sha256']=SHA(a.truth/'receipt.json')
 (a.out/'clip-controls.json').write_text(json.dumps(R,indent=2)+'\n');z['clip_controls_sha256']=SHA(a.out/'clip-controls.json');(a.out/'freeze.json').write_text(json.dumps(z,indent=2)+'\n');print(z['derived_glb_sha256'],len(R),'actual native clips',flush=True)
if __name__=='__main__':main()
