import * as T from 'three';
import {penPass} from '../../base/drawing/illustration';
/** Browser fixture on real WebGL output. Identical-looking opaque surfaces
 * with independently defined geometry and group semantics. No role input. */
export function physicalPenFixture(){
 const W=400,H=240,renderer=new T.WebGLRenderer({alpha:true,antialias:true,preserveDrawingBuffer:true});
 renderer.setSize(W,H);renderer.setClearColor(0,0);
 const scene=new T.Scene(),cam=new T.OrthographicCamera(-2,2,1.2,-1.2,.1,20);cam.position.set(0,0,6);cam.lookAt(0,0,0);
 const paint=new T.MeshBasicMaterial({color:0xe3cba7,side:T.FrontSide});
 function panel(name:string,w:number,h:number,x:number,z:number){const m=new T.Mesh(new T.PlaneGeometry(w,h),paint);m.name=name;m.position.set(x,0,z);scene.add(m);return m;}
 const back=panel('back',3,1.8,0,0),front=panel('front',.8,1.2,-.65,.15);
 const left=panel('left',.65,1.2,.525,.15),right=panel('right',.65,1.2,1.175,.15);
 const original=scene.children.slice(),legacy=penPass(renderer,scene,cam);
 const shared=penPass(renderer,scene,cam,{widthPx:1.4,strength:1,ink:[.015,.011,.008],depthThreshold:.025,group:()=> 'all'});
 const split=penPass(renderer,scene,cam,{widthPx:1.4,strength:1,ink:[.015,.011,.008],depthThreshold:.025,group:m=>m.name});
 for(const v of [legacy,shared,split])v.size(W,H);
 function capture(p:typeof legacy){
  p.render();
  if([back,front,left,right].some(m=>m.material!==paint)||scene.children.some((m,i)=>m!==original[i]))throw Error('Physical pen changed scene/material');
  const bytes=new Uint8Array(W*H*4),gl=renderer.getContext();gl.readPixels(0,0,W,H,gl.RGBA,gl.UNSIGNED_BYTE,bytes);return bytes;
 }
 const old=capture(legacy),depth=capture(shared),groups=capture(split);
 const luminance=(a:Uint8Array,x:number,y:number)=>{const k=(y*W+x)*4;return .21*a[k]+.72*a[k+1]+.07*a[k+2];};
 const band=(a:Uint8Array,x:number)=>Math.min(...Array.from({length:7},(_,i)=>luminance(a,x-3+i,120)));
 // For 400 px / 4 world units, the depth boundary x=-.25 is
 // x=175 and the coplanar semantic seam x=.85 is x=285.
 const facts={depthLegacy:band(old,175),depthPhysical:band(depth,175),seamShared:band(depth,285),seamSplit:band(groups,285),alphaChanged:0};
 for(let i=3;i<old.length;i+=4)if(old[i]!==depth[i]||old[i]!==groups[i])facts.alphaChanged++;
 if(!(facts.depthPhysical<facts.depthLegacy-25&&facts.seamSplit<facts.seamShared-25&&facts.alphaChanged===0))throw Error('Physical pen fixture failed: '+JSON.stringify(facts));
 let rejected=false;try{penPass(renderer,scene,cam,{widthPx:-1})}catch{rejected=true}if(!rejected)throw Error('Invalid pen width accepted');
 const broken=penPass(renderer,scene,cam,{group:m=>m===right?'':'ok'});broken.size(W,H);
 rejected=false;try{broken.render()}catch{rejected=true}
 if(!rejected||[back,front,left,right].some(m=>m.material!==paint)||renderer.getRenderTarget()!==null)throw Error('Invalid group did not restore materials and caller target');
 const external=new T.WebGLRenderTarget(W,H);renderer.setRenderTarget(external);renderer.autoClear=false;
 rejected=false;try{broken.render()}catch{rejected=true}
 if(!rejected||renderer.autoClear!==false||renderer.getRenderTarget()!==external)throw Error('Caller render state leaked after exception');
 shared.size(W,H);renderer.setClearColor(0xff0000,1);renderer.clear(true,true,true);renderer.setClearColor(0,0);shared.render();if(renderer.getRenderTarget()!==external||renderer.autoClear!==false)throw Error('Caller render state leaked after ordinary pass');
 const uncovered=new Uint8Array(4);renderer.readRenderTargetPixels(external,1,1,1,1,uncovered);if(uncovered[0]!==255||uncovered[1]!==0||uncovered[2]!==0||uncovered[3]!==255)throw Error('Caller compositing lost uncovered pixels '+uncovered.join(','));
 rejected=false;try{shared.size(0,H)}catch{rejected=true}if(!rejected)throw Error('Invalid pen size accepted');
 paint.transparent=true;rejected=false;try{shared.render()}catch{rejected=true}paint.transparent=false;
 if(!rejected||renderer.getRenderTarget()!==external||left.material!==paint)throw Error('Transparent surface accepted or state leaked');
 const glass=new T.MeshPhysicalMaterial({transmission:.5,transparent:false});left.material=glass;rejected=false;try{shared.render()}catch{rejected=true}if(!rejected||renderer.getRenderTarget()!==external||left.material!==glass)throw Error('Transmissive material accepted or state leaked');left.material=paint;glass.dispose();
 renderer.setRenderTarget(null);renderer.autoClear=true;external.dispose();broken.dispose();
 for(const v of [legacy,shared,split])v.dispose();for(const m of [back,front,left,right])m.geometry.dispose();paint.dispose();renderer.dispose();return facts;
}
