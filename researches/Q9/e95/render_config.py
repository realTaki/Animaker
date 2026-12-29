from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent));from source import *
D=Path(__file__).resolve().parent
from export import ilock
ilock('prereg.sha256');ilock('candidate-freeze.sha256')
c=J(D/'held-config.json');dump(D/'held-render-config.json',{'fineResolution':c['resolution'],'cases':c['cases'],'camera':{'target':c['cameraTarget'],'spanM':c['cameraSpanM']},'assets':{'source':str(s61.paths('PC')['native']),'A':str(D/'candidates/A.glb'),'B':str(D/'candidates/B.glb')}})
