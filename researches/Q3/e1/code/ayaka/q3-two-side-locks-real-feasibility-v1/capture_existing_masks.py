"""Additional oracle visible-ID channel only for the two already-acquired target cameras."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent
B=D.parent/'q3-visible-marker-selection-real-v1';T=D.parent/'q3-targeted-side-views-real-v1'
sys.path.insert(0,str(B))
from source_oracle import source,render
from photometry import camera
from initial_capture import PALETTE
p,f,i,_,stats=source()
dec=json.loads((T/'train/extra-view-decisions.json').read_text());out=[]
for j,ang in enumerate(dec['T']):
 vi,rgb=render(p,f,i,camera(*ang));old=np.array(Image.open(T/f'train/T-rgb-{j:02}.png'));assert np.array_equal(old,rgb),'same actual acquisition RGB must exactly match'
 path=D/f'id-extra-{j:02}.png';assert not path.exists();Image.fromarray(PALETTE[vi]).save(path)
 out.append({'angle':ang,'sameActualRGBBytePixels':True,'actualRGBInputSHA256':hashlib.sha256((T/f'train/T-rgb-{j:02}.png').read_bytes()).hexdigest(),'visibleIDNewChannelSHA256':hashlib.sha256(path.read_bytes()).hexdigest()})
(D/'same-camera-oracle-receipt.json').write_text(json.dumps({'scope':'same two already acquired selected target camera orientations re-rendered only to observe visible true component ID; ideal source-assisted extra channel, no source 3D/hidden pixels exported or held access','views':out},indent=2))
