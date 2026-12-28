// Browser-only, standard native GLB display. No model edits or remote code.
import * as T from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';

export async function createRoleViewer(host, featured) {
  const response=await fetch(featured.publicModel);
  if(!response.ok)throw Error('Model unavailable');
  const bytes=await response.arrayBuffer();
  if(bytes.byteLength!==featured.bytes)throw Error('Model size differs from selection');
  const digest=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(b=>b.toString(16).padStart(2,'0')).join('');
  if(digest!==featured.sourceModelSHA256)throw Error('Model identity differs from selection');
  const asset=await new GLTFLoader().parseAsync(bytes,'');
  const scene=new T.Scene();scene.add(asset.scene);
  scene.background=new T.Color(0xf0f3f7);
  scene.add(new T.HemisphereLight(0xfff8ee,0xa8a8b3,1.6));
  const key=new T.DirectionalLight(0xfff5e8,2);key.position.set(-2,3,4);scene.add(key);
  const fill=new T.DirectionalLight(0xe7efff,.75);fill.position.set(2,2,-3);scene.add(fill);
  // Count actual native draw meshes, indices, skin joints and animation roster before showing.
  let parts=0,triangles=0,skins=0;const joints=new Set();
  asset.scene.traverse(n=>{if(n.isMesh){parts++;triangles+=(n.geometry.index?.count??n.geometry.attributes.position.count)/3;if(n.isSkinnedMesh){skins++;n.skeleton.bones.forEach(b=>joints.add(b.uuid));}}});
  const actual={parts,triangles,skinJoints:joints.size,clips:asset.animations.length};
  if(!skins||Object.keys(featured.native).some(k=>actual[k]!==featured.native[k]))throw Error('Native geometry/skin roster differs');
  asset.scene.updateMatrixWorld(true);
  let box=new T.Box3().setFromObject(asset.scene,true);
  const size=box.getSize(new T.Vector3()),center=box.getCenter(new T.Vector3());
  if(!(size.y>0&&Number.isFinite(size.y)&&size.x>0&&size.z>0))throw Error('Invalid full model bounds');
  const renderer=new T.WebGLRenderer({antialias:true,alpha:false,powerPreference:'low-power',preserveDrawingBuffer:true});
  renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.NoToneMapping;
  renderer.setPixelRatio(Math.min(2,window.devicePixelRatio||1));
  const canvas=renderer.domElement;canvas.className='viewer-canvas';canvas.tabIndex=0;
  const camera=new T.OrthographicCamera(-1,1,1,-1,.01,Math.max(10,size.length()*10));
  const controls=new OrbitControls(camera,canvas);controls.target.copy(center);controls.enablePan=false;
  controls.enableDamping=false;controls.minZoom=.45;controls.maxZoom=3.5;
  controls.minPolarAngle=.025;controls.maxPolarAngle=Math.PI-.025;
  controls.touches.ONE=T.TOUCH.ROTATE;controls.touches.TWO=T.TOUCH.DOLLY_PAN;
  const distance=Math.max(3,size.length()*2);
  const place=(yaw=0)=>{const a=yaw*Math.PI/180;controls.target.copy(center);camera.position.copy(center).add(new T.Vector3(Math.sin(a),0,Math.cos(a)).multiplyScalar(distance));camera.zoom=1;camera.lookAt(center);camera.updateProjectionMatrix();controls.update();};
  let active=true;let frame=0;
  function draw(){if(!active)return;renderer.render(scene,camera);frame++;
    host.dataset.camera=JSON.stringify({position:camera.position.toArray(),target:controls.target.toArray(),zoom:camera.zoom});
    host.dataset.frames=String(frame);
  }
  function resize(){
    if(!active)return;
    const w=host.clientWidth,h=host.clientHeight;if(w<1||h<1)return;
    const aspect=w/h;
    // Auto-fit every full-body scene, with margin for all orbit directions.
    const half=Math.max(size.y/2,Math.hypot(size.x,size.z)/(2*aspect))*1.14;
    camera.left=-half*aspect;camera.right=half*aspect;camera.top=half;camera.bottom=-half;camera.updateProjectionMatrix();
    renderer.setSize(w,h,false);draw();
  }
  function zoom(f){camera.zoom=T.MathUtils.clamp(camera.zoom*f,controls.minZoom,controls.maxZoom);camera.updateProjectionMatrix();controls.update();draw();}
  function reset(){place(0);draw();}
  controls.addEventListener('change',draw);
  canvas.addEventListener('keydown',e=>{
    if(['+','=','-','_','Home','ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)){e.preventDefault();
      if(e.key==='+'||e.key==='=')zoom(1.18);else if(e.key==='-'||e.key==='_')zoom(1/1.18);else if(e.key==='Home')reset();else{
        const v=camera.position.clone().sub(controls.target),sphere=new T.Spherical().setFromVector3(v);
        if(e.key==='ArrowLeft')sphere.theta-=.18;if(e.key==='ArrowRight')sphere.theta+=.18;
        if(e.key==='ArrowUp')sphere.phi=Math.max(.05,sphere.phi-.14);if(e.key==='ArrowDown')sphere.phi=Math.min(Math.PI-.05,sphere.phi+.14);
        camera.position.copy(controls.target).add(new T.Vector3().setFromSpherical(sphere));controls.update();draw();
      }
    }
  });
  host.append(canvas);host.dataset.modelSha=digest;host.dataset.native=JSON.stringify(actual);
  host.dataset.bounds=JSON.stringify([box.min.toArray(),box.max.toArray()]);
  place();resize();
  const observer=new ResizeObserver(resize);observer.observe(host);
  host.dataset.ready='true';
  return {canvas,zoomIn:()=>zoom(1.18),zoomOut:()=>zoom(1/1.18),reset,
    dispose(){active=false;observer.disconnect();controls.dispose();renderer.dispose();canvas.remove();}};
}
