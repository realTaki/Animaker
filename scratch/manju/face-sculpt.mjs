import controls from './face-sculpt-controls.json' with {type:'json'};
import balancedControls from './face-sculpt-balanced-controls.json' with {type:'json'};
import eyes from './eye-sculpt-controls.json' with {type:'json'};
import {lateralCheekPoint} from './cheek-sculpt.mjs';
import {mandiblePoint} from './jaw-sculpt.mjs';
import * as T from 'three';
const sat=x=>Math.max(0,Math.min(1,x)),smooth=x=>{x=sat(x);return x*x*(3-2*x)};
// Fixed role shape parameter field from actual calibrated source contours.
// Applies in the same anatomical coordinates to neutral, poses and
// anchored face surfaces. Never receives a camera or an image.
export function faceSculptPoint(p,mode='local'){
 const cfg=mode==='balanced'?balancedControls:controls,[zstart,zwidth]=cfg.z_mask??[-.13,.16];
 const [x,y,z]=p,f=smooth((.38-y)/.10)*smooth((y+.13)/.18)*smooth((z-zstart)/zwidth),q=p.slice();let i=0;
 for(const [,c,s,axes] of cfg.spec){
  const w=f*Math.exp(-.5*(((Math.abs(x)-c[0])/s[0])**2+((y-c[1])/s[1])**2+((z-c[2])/s[2])**2));
  for(const k of axes)q[k]+=cfg.coeff[i++]*w*(k===0?Math.tanh(x/.04):1)
 }
 return q
}
// Actual fixed ocular region field; no projected eye or camera blending.
// Move the true eyelid/iris/sclera/ink and the neighboring skin together.
export function eyeSculptPoint(p,mode=true){
 const [x,y,z]=p,ax=Math.abs(x),w=smooth((ax-.045)/.046)*smooth((.37-ax)/.04)*smooth((y-.20)/.052)*smooth((.49-y)/.065)*smooth((z-.07)/.16),q=p.slice();
 const [dx,dy,dz]=eyes.offset_H;
 q[0]+=Math.tanh(x/.04)*w*dx;
 q[1]+=w*(dy+(y-.357)*(eyes.vertical_scale-1));
 q[2]+=w*dz;
 if(['aperture','faceted'].includes(mode)){
  // Compress the peripheral eyelid/socket rather than the iris diameter,
  // and adjust the actual fixed eye-surface tangent. The source showed
  // overwide eye whites and premature visibility of the far eye.
  const t=w*(1-smooth((Math.abs(y-.35)-.058)/.095)),d=ax-.192;
  q[0]-=Math.sign(x)*.155*d*t*smooth((Math.abs(d)-.043)/.080);
  q[1]-=.15*d*t;
  q[2]-=.16*d*t;
  if(mode==='faceted'){
   // Preserve the true anatomical iris center; bring the scleral
   // peripheral aperture closer to the narrower source while releasing
   // the overly compressed vertical center. Both eyes and skin follow
   // the same fixed spatial field, also in every expression pose.
   q[0]-=Math.sign(x)*.11*d*t*smooth((Math.abs(d)-.045)/.075);
   q[1]+=.045*(y-.350)*w;
  }
 }
 return q;
}
export function sculptBust(root,data,{face=true,eye=false,cheek=false,jaw=false}={}){
 const deform=(p,allowCheek=true)=>{let q=face?faceSculptPoint(p,face==='balanced'?'balanced':'local'):p.slice();if(eye)q=eyeSculptPoint(q,eye);if(cheek&&allowCheek)q=lateralCheekPoint(q);return jaw&&allowCheek?mandiblePoint(q):q};
 const eyePart=/^(left|right) (sclera|iris rim|red iris pigment|pupil|lower catchlight|upper eyeliner|fine lower lash|tapered outer wing|shorter lash spike|brow|lid crease|lower lash)$/;
 // Use the original role-world positions of each actual skin and face
 // anchor mesh, preserving its existing local transform and topology.
 root.updateMatrixWorld(true);const v=new T.Vector3();
 root.traverse(o=>{
  if(!o.isMesh||!['head-neck','face-anchor'].includes(o.userData.region))return;
  const p=o.geometry.attributes.position,m=o.matrixWorld.clone(),inv=m.clone().invert();
  for(let i=0;i<p.count;i++){v.fromBufferAttribute(p,i).applyMatrix4(m);v.fromArray(deform(v.toArray(),!eyePart.test(o.name))).applyMatrix4(inv);p.setXYZ(i,v.x,v.y,v.z)}
  p.needsUpdate=true;o.geometry.computeVertexNormals();o.geometry.computeBoundingSphere()
 });
 return {...data,low:{...data.low,vertices:data.low.vertices.map(p=>deform(p))},high:{...data.high,vertices:data.high.vertices.map(p=>deform(p))}}
}
