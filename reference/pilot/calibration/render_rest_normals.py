"""Capture actual rasterized smooth/triangle normals, part IDs and PBR of a Pilot GLB.
Usage: CHROMIUM_PATH=... python -m reference.pilot.calibration.render_rest_normals MODEL OUTPUT
Uses the standard Three.js GLTFLoader and the Pilot author-sheet camera calibration.
All requests are served from the local asset or the in-memory bundle.
"""
import argparse,base64,json,math,os,subprocess
from pathlib import Path

PAGE = """
import * as T from 'three';
import {applyStudyPose,authorPose,cameraReceipt} from './reference/pilot/calibration/author-camera';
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
 window.pose=a=>{applyStudyPose(camera,c,authorPose(a));return cameraReceipt(camera,480,520);};
 window.shot=(k,a)=>{model.traverse(o=>{if(o.isMesh)o.material=o.userData.passes[k];});
  window.currentCamera=window.pose(a);
  rdr.render(scene,camera);return rdr.domElement.toDataURL('image/png');};
},undefined,e=>window.failure=String(e));"""

def check_camera(actual, expected, tol=2e-7):
    if (not isinstance(actual.get('size'),list) or len(actual['size'])!=2 or
        any(type(x) is not int or x<=0 for x in actual['size']) or actual['size']!=expected.get('size')):
        raise ValueError('Camera viewport mismatch')
    for k in ('projection','world'):
        a,b=actual.get(k,[]),expected.get(k,[])
        if len(a)!=16 or len(b)!=16 or not all(math.isfinite(x) and math.isfinite(y) for x,y in zip(a,b)):
            raise ValueError('Missing or non-finite camera matrix: '+k)
        error=max(abs(x-y) for x,y in zip(a,b))
        if error>tol: raise ValueError(f'{k} camera matrix mismatch: {error}')

def preflight(out,angles,expected):
    if not angles or len(set(angles))!=len(angles): raise ValueError('Expected distinct target angles')
    if expected is None: return
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Verified evidence needs a new or empty output directory')
    for a in angles:
        if str(a) not in expected:raise ValueError(f'No RGB camera receipt at yaw {a}')
        check_camera(expected[str(a)],expected[str(a)])

def main(model,out,angles,expected=None):
    preflight(out,angles,expected)
    from playwright.sync_api import sync_playwright
    root=Path(__file__).resolve().parents[3]
    bundle=subprocess.run([str(root/'node_modules/.bin/esbuild'),'--bundle','--log-level=error'],cwd=root,
                          input=PAGE.encode(),capture_output=True,check=True).stdout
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
        # Validate every target before taking any picture. No partial or stale evidence batch.
        if expected is not None:
            for a in angles:check_camera(pg.evaluate('a=>window.pose(a)',a),expected[str(a)])
        measured={}; pending={}
        for k in range(4):
            for a in angles:
                data=pg.evaluate('([k,a])=>window.shot(k,a)',[k,a])
                m=pg.evaluate('window.currentCamera');measured[str(a)]=m
                if expected is not None:
                    check_camera(m, expected[str(a)])
                pending[f'{k}-{a}.png']=base64.b64decode(data.split(',',1)[1])
        browser.close()
        if errors:raise RuntimeError(errors)
    preflight(out,angles,expected)
    out.mkdir(exist_ok=True,parents=True)
    for name,picture in pending.items():(out/name).write_bytes(picture)
    (out/'camera-matrices.json').write_text(json.dumps(measured,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--angles',default='0,26,90,-90,180')
    p.add_argument('--expected-cameras',type=Path,help='Live RGB viewer receipts keyed by yaw; refuse mismatched projection/world/viewport before saving images')
    a=p.parse_args();main(a.model,a.out,[int(x) for x in a.angles.split(',')],json.loads(a.expected_cameras.read_text()) if a.expected_cameras else None)
