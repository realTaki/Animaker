"""Capture actual rasterized smooth/triangle normals, part IDs and PBR of a Pilot GLB.
Usage: CHROMIUM_PATH=... python -m reference.pilot.calibration.render_rest_normals MODEL OUTPUT
Uses the standard Three.js GLTFLoader and the Pilot author-sheet camera calibration.
All requests are served from the local asset or the in-memory bundle.
"""
import argparse,base64,os,subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright

PAGE = """
import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
const rdr=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});rdr.setSize(480,520);
const scene=new T.Scene();scene.background=new T.Color(14014431);
const lamp=new T.DirectionalLight(16775410,2.2);lamp.position.set(-2,4,5);
scene.add(lamp,new T.HemisphereLight(16119295,8420491,1.2));
const camera=new T.OrthographicCamera(-.17*480/520,.17*480/520,.17,-.17,.01,100);
new GLTFLoader().load('model.glb', asset=>{
 const model=asset.scene;scene.add(model);model.updateMatrixWorld(true);
 const c=new T.Vector3();model.getObjectByName('Head').getWorldPosition(c);c.y+=.108;
 const make=k=>{const m=new T.MeshStandardMaterial({side:T.DoubleSide,toneMapped:false});
  m.onBeforeCompile=s=>{s.fragmentShader=s.fragmentShader.replace('#include <opaque_fragment>', k===0?
   'gl_FragColor=vec4(.5+.5*normalize(normal),1.);':'gl_FragColor=vec4(.5+.5*normalize(cross(dFdx(vViewPosition),dFdy(vViewPosition))),1.);')
   .replace('#include <colorspace_fragment>','').replace('#include <tonemapping_fragment>','').replace('#include <fog_fragment>','');};
  m.customProgramCacheKey=()=>String(k);return m;};
 const smooth=make(0),triangle=make(1);
 model.traverse(o=>{if(o.isMesh)o.userData.passes=[smooth,triangle,new T.MeshBasicMaterial({
   color:o.name==='Face'?0xff0000:o.name==='Hair'?0x0000ff:0x00ff00,side:T.DoubleSide}),o.material];});
 window.shot=(k,a)=>{model.traverse(o=>{if(o.isMesh)o.material=o.userData.passes[k];});
  const t=a*Math.PI/180;camera.position.set(c.x+5*Math.sin(t),c.y,c.z+5*Math.cos(t));
  if(a===26)camera.position.y+=5*Math.tan(-2.3*Math.PI/180);
  camera.up.set(0,1,0);camera.lookAt(c);if(a===26)camera.rotateZ(3.5*Math.PI/180);
  camera.updateMatrixWorld(true);rdr.render(scene,camera);return rdr.domElement.toDataURL('image/png');};
},undefined,e=>window.failure=String(e));"""

def main(model,out,angles):
    root=Path(__file__).resolve().parents[3]
    bundle=subprocess.run([str(root/'node_modules/.bin/esbuild'),'--bundle','--log-level=error'],cwd=root,
                          input=PAGE.encode(),capture_output=True,check=True).stdout
    out.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'),
            args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--single-process'])
        pg=browser.new_page();errors=[];pg.on('pageerror',lambda e:errors.append(str(e)))
        def route(r):
            url=r.request.url
            if url.endswith('model.glb'):r.fulfill(path=model.resolve(),content_type='model/gltf-binary')
            elif url.endswith('app.js'):r.fulfill(body=bundle,content_type='text/javascript')
            elif url=='http://normal-study.local/':r.fulfill(body='<script defer src="app.js"></script>',content_type='text/html')
            else:r.abort()
        pg.route('http://normal-study.local/**',route);pg.goto('http://normal-study.local/')
        pg.wait_for_function('!!window.shot||!!window.failure',timeout=150000)
        if pg.evaluate('window.failure'):raise RuntimeError(pg.evaluate('window.failure'))
        for k in range(4):
            for a in angles:
                data=pg.evaluate('([k,a])=>window.shot(k,a)',[k,a])
                (out/f'{k}-{a}.png').write_bytes(base64.b64decode(data.split(',',1)[1]))
        browser.close()
        if errors:raise RuntimeError(errors)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--angles',default='0,26,90,-90,180')
    a=p.parse_args();main(a.model,a.out,[int(x) for x in a.angles.split(',')])
