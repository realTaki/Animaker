"""One selected actual source oracle camera acquisition; no candidate visibility pre-probing."""
from pathlib import Path
import json,sys,time
from PIL import Image
D=Path(__file__).parent;PREV=D.parent/'q3-visible-marker-selection-real-v1'
sys.path.insert(0,str(PREV))
from source_oracle import source,render
from marker_capture import initial,selected,source_oracle_observe
from photometry import camera
if __name__=='__main__':
 arm,idx=sys.argv[1:];idx=int(idx);assert arm in ['G','T'] and idx in [0,1]
 dec=json.loads((D/'train/extra-view-decisions.json').read_text());ang=dec[arm][idx];p=D/f'train/{arm}-obs-{idx:02}.json';img=D/f'train/{arm}-rgb-{idx:02}.png';assert not p.exists() and not img.exists()
 P,F,I,A,stats=source();ann=json.loads((PREV/'annotation/marks.json').read_text());ini=initial(P,F,I);B,status=selected(P,F,I,ann,ini);assert len(B)==16 and all(x['status']=='valid'for x in status)
 t=time.perf_counter();vi,rgb=render(P,F,I,camera(*ang));marks=source_oracle_observe(P,F,I,B,ang,vi)
 Image.fromarray(rgb).save(img);q={'view':8+idx,'angle':ang,'camera':camera(*ang).tolist(),'marks':marks,'captureSeconds':time.perf_counter()-t};p.write_text(json.dumps(q,indent=1))
 print(arm,ang,'marks',len(marks),'side',sum(n.startswith(('C2','C3'))for n in marks),flush=True)
