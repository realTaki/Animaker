"""Reuse original exact native full8 exporter, changing only actual output path and new locked clip roster."""
from pathlib import Path
import hashlib,sys,json
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_ORIGINAL_SKIRT_STUDY}');sys.path.insert(0,str(BASE))
from phase_roster import HELD
assert hashlib.sha256((BASE/'export_native.py').read_bytes()).hexdigest()=='a4199619c0af5e10e7b56fb6c6f452d98e8abadbd76c1d980d3a2d8e43af3229'
import export_native as ex
ex.D=D;ex.CLIPS=HELD
if __name__=='__main__':ex.main()
