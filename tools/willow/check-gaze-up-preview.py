"""Optional actual no-Clay browser UI smoke. Requires Playwright, Pillow,
NumPy and CHROMIUM_PATH; no network or original reference data."""
from io import BytesIO
from pathlib import Path
import os,sys,json,hashlib,base64
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
file=Path(sys.argv[1]if len(sys.argv)>1 else 'dist/willow-wardrobe.html').resolve()
with sync_playwright()as p:
 b=p.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'),headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage'])
 tab=b.new_page(viewport={'width':1350,'height':1000});errors=[];tab.on('pageerror',lambda e:errors.append(str(e)));tab.goto(file.as_uri());tab.wait_for_function("!!window.willowStudy && document.body.classList.contains('ready')",timeout=90000)
 assert tab.locator('#gazeUp').count()==1
 data=[]
 for value in [0,1,0]:
  tab.locator('#gazeUp').evaluate('(e,v)=>{e.value=String(v);e.dispatchEvent(new Event("input",{bubbles:true}))}',value)
  png=base64.b64decode(tab.evaluate('window.willowStudy.capture(0,"standing")').split(',',1)[1]);data.append(png)
 b.close();assert not errors,errors
 a,c,z=[np.asarray(Image.open(BytesIO(png)).convert('RGBA')).astype(int)for png in data]
 changed=int(np.count_nonzero(np.any(a!=c,axis=2)));assert changed>0 and np.array_equal(a,z)
 r={'htmlSHA256':hashlib.sha256(file.read_bytes()).hexdigest(),'changedPixels':changed,'samePoseCameraRestored':True,'pixelSHA256':[hashlib.sha256(v).hexdigest()for v in data],'scope':'Actual running role no-Clay preview slider only; no source pictures.'}
 print(json.dumps(r,indent=2))
