"""Load the generated single-file standard viewer with Chromium; no server or game runtime."""
import argparse,base64,hashlib,io,math
from pathlib import Path
from playwright.sync_api import sync_playwright
from PIL import Image,ImageChops

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path,nargs='?',default=Path('dist'));p.add_argument('--chromium');p.add_argument('--software',action='store_true');a=p.parse_args()
 asset=(a.directory/'anime-pilot.glb').read_bytes();digest=hashlib.sha256(asset).hexdigest()
 assert all(hashlib.sha256((a.directory/n).read_bytes()).hexdigest()==digest for n in ('anime-pilot-portable.glb','anime-pilot-quad.glb','anime-pilot-fixed.glb'))
 with sync_playwright() as w:
  browser=w.chromium.launch(executable_path=a.chromium,args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage'] if a.software else [])
  page=browser.new_page(viewport={'width':580,'height':650});errors=[];requests=[];page.on('pageerror',lambda e:errors.append(str(e)));page.on('request',lambda r:requests.append(r.url[:80]))
  page.goto((a.directory/'index.html').resolve().as_uri(),timeout=180000);page.wait_for_function("document.querySelector('#status').dataset.ready==='true'||document.querySelector('#status').dataset.error==='true'",timeout=120000)
  receipt=page.evaluate('window.pilotPortable?.receipt');assert receipt,(page.locator('#status').inner_text(),errors)
  assert receipt['sha256']==digest and receipt['bytes']==len(asset) and (receipt['meshes'],receipt['clips'],receipt['tracks'],receipt['eyeMeshes'],receipt['physicalLids'],receipt['portableHairUV'])==(34,29,1171,2,2,1)
  assert not any(u.startswith(('https:','http:')) for u in requests),requests
  names=page.evaluate('pilotPortable.clips');assert {'Idle_Loop','Walk_Loop'}<=set(names)
  poses=[page.evaluate('([n,t])=>pilotPortable.sample(n,t)',[n,t]) for n in ('Idle_Loop','Walk_Loop') for t in (0,.27,.67)]
  assert all(len(p)==16 and all(math.isfinite(v) for v in p) for p in poses) and len({tuple(round(x,8) for x in p) for p in poses})==6,'No real animated bone motion'
  page.locator('#zoom').click()
  def picture(q,m):
   vals=page.evaluate('([q,m])=>pilotPortable.pose(q,m)',[q,m]);raw=page.locator('canvas').evaluate("c=>c.toDataURL('image/png')");im=Image.open(io.BytesIO(base64.b64decode(raw.split(',')[1]))).convert('RGB');assert vals['mouth']==m
   for i,v in enumerate(vals['lid'][:3]):assert abs(v-max(0,1-abs(3*q-i-1)))<1e-6
   return im
  a0,a1,a2,a3=picture(0,0),picture(2/3,0),picture(1,0),picture(0,1)
  def count(x,y):return sum(max(p)>8 for p in ImageChops.difference(x,y).getdata())
  changes=[count(a0,img) for img in (a1,a2,a3)];assert min(changes)>10,changes
  assert not errors,errors;print({'ordinaryGLTFLoader':receipt,'distinctRealHeadMatrices':len({tuple(p) for p in poses}),'pixelsChangedHalfOrFullBlinkAndOpenMouth':changes,'externalRequests':0});browser.close()
if __name__=='__main__':main()
