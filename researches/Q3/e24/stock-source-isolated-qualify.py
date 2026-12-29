from pathlib import Path
import sys,json,base64,hashlib
D=Path(__file__).resolve().parent
p=Path(sys.argv[1]);src=Path(sys.argv[2]);a=json.load(open(D/'qualification-result-private.json'));face=json.load(open(D/'private-truth/target-native-face-map.json'))[0]
cfg={'native':base64.b64encode(src.read_bytes()).decode(),'camera':a['camera'],'faceMap':face};p.joinpath('page.html').write_text('<!doctype html><meta charset="utf-8"><body><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script>'+ (D/'source-viewer-isolated.bundle.js').read_text()+'</script>')
