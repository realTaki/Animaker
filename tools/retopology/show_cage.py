"""Real WebGL offscreen diagnostic: draw the actual editable quad cage.
Use its polygon boundaries, not the GLB evaluator's final triangle diagonals."""
import argparse,base64,io,json,os,subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from playwright.sync_api import sync_playwright
parser=argparse.ArgumentParser();parser.add_argument('json');parser.add_argument('output');a=parser.parse_args();q=json.loads(Path(a.json).read_text());o=Path(a.output);o.mkdir(exist_ok=True,parents=True)
js="""
import * as T from 'three';
window.make=(m)=>{
 const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.setSize(430,500);
 renderer.setClearColor(0xe8ecef);document.body.appendChild(renderer.domElement);const s=new T.Scene(),g=new T.BufferGeometry();
 g.setAttribute('position',new T.Float32BufferAttribute(m.vertices.flat(),3));
 const z=new Set(),e=[];for(const f of m.faces)for(let j=0;j<4;j++){const a=f[j],b=f[(j+1)%4],k=Math.min(a,b)+':'+Math.max(a,b);if(!z.has(k)){z.add(k);e.push(a,b);}}
 g.setIndex(m.faces.flatMap(([a,b,c,d])=>[a,b,c,a,c,d]));g.computeVertexNormals();const mat=new T.MeshStandardMaterial({color:0xd3c3b4,roughness:.98,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:2});s.add(new T.Mesh(g,mat));const w=g.clone();w.setIndex(e);s.add(new T.LineSegments(w,new T.LineBasicMaterial({color:0x334556})));
 for(const [key,rings] of Object.entries(m.loops)){const r=rings[3];const hh=g.clone();hh.setIndex(r.flatMap((a,j)=>[a,r[(j+1)%r.length]]));s.add(new T.LineSegments(hh,new T.LineBasicMaterial({color:key.startsWith('Orbit')?0x008f96:0xa02e46})));}
 s.add(new T.HemisphereLight(0xffffff,0x9e8e80,1.7));const sun=new T.DirectionalLight(0xffffff,2);sun.position.set(-3,5,5);s.add(sun);
 const p=g.getAttribute('position');g.computeBoundingBox();const c=g.boundingBox.getCenter(new T.Vector3());const cam=new T.OrthographicCamera(-.118*.86,.118*.86,.118,-.118,.02,8);
 window.shot=v=>{const a=v*Math.PI/180;cam.position.set(c.x+2*Math.sin(a),c.y,c.z+2*Math.cos(a));cam.lookAt(c);renderer.render(s,cam);return renderer.domElement.toDataURL();};
};
"""
bundle=o/'webgl.js';subprocess.run(['node_modules/.bin/esbuild','--bundle','--platform=browser','--format=iife','--outfile='+str(bundle)],input=js,text=True,check=True)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20);sheet=Image.new('RGB',(1290,1126),'#eef2f4');d=ImageDraw.Draw(sheet);d.text((12,13),f"Editable neutral head  /  {len(q['vertices']):,} controls, {len(q['faces']):,} quads  /  real control edges",font=font,fill='#21364a')
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH','/tmp/chromium'),args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--single-process']);p=b.new_page();p.add_script_tag(content=bundle.read_text());p.evaluate('x=>window.make(x)',q)
 for i,yaw in enumerate([0,40,90,-40,-90,166]):
  data=base64.b64decode(p.evaluate('x=>window.shot(x)',yaw).split(',')[1]);pic=Image.open(io.BytesIO(data)).convert('RGB');pic.save(o/f'cage-{yaw}.png')
  xx=i%3*430;yy=62+i//3*532;sheet.paste(pic,(xx,yy+32));d.text((xx+12,yy+2),f'{yaw:+} deg',font=font,fill='#21354d')
 b.close()
sheet.save(o/'neutral-control-six.jpg',quality=92)
