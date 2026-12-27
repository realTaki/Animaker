import assert from 'node:assert/strict';
import {BufferGeometry,Float32BufferAttribute} from 'three';
import {bilateralWidthChart,supportedDepthTravel} from '../../adapters/model/supported-depth-travel';
const close=(v:number,w:number,tol=1e-6)=>assert(Math.abs(v-w)<=tol,`${v} != ${w}`);
for(const scale of [.01,1,1000]){
 const g=new BufferGeometry();
 // Non-character wedge: X=.5+.3Z, local Y and Z span [0,2]. Only this
 // true triangle pair is used; there is no profile, skeleton, or renderer.
 const p=[.5,0,0,.5,2,0,1.1,2,2,1.1,0,2].map(v=>v*scale);
 g.setAttribute('position',new Float32BufferAttribute(p,3));g.setIndex([0,1,2,0,2,3]);
 const chart={rows:41,columns:41,y0:0,z0:0,step:.05*scale,sigmaCells:1,radiusCells:2};
 const h=bilateralWidthChart(g,chart),y=scale,z=.7*scale;close(h(y,z)!/scale,.71);
 assert.equal(h(2.1*scale,z),null);
 const cfg={depth:.2*scale,gap:.005*scale,softness:.01*scale,derivativeStep:.0001*scale,minDet:.01,weight:()=>1};
 const edit=supportedDepthTravel(h,cfg),at=h(y,z)!;
 for(const sign of [-1,1]){
  const near=edit.point(sign*(at+cfg.gap),y,z),far=edit.point(sign*(at+.14*scale),y,z);
  close(near[2]/scale,.9);close(near[1]/scale,1);close(Math.abs(near[0])/scale,.775);
  assert(Math.abs(far[0])>Math.abs(near[0]));assert(Math.abs(far[0])/scale<.865);
  const [,normal]=edit.frame(sign*(at+.05*scale),y,z,1,0,0);close(Math.hypot(...normal),1);
 }
 assert.deepEqual(supportedDepthTravel(h,{...cfg,weight:()=>0}).frame(0,0,0,0,1,0),[[0,0,0],[0,1,0]]);
 assert.throws(()=>edit.point(at,y,1.94*scale),/support chart/);
 assert.throws(()=>supportedDepthTravel(h,{...cfg,softness:0}));
 assert.throws(()=>supportedDepthTravel(h,{...cfg,weight:()=>NaN}).point(at,y,z));
 // Reverse the map in its own travel coordinate: post frames must reject it.
 assert.throws(()=>supportedDepthTravel(h,{...cfg,depth:.8*scale,weight:(_x,_y,z)=>.5-2*(z/scale-.7)}).frame(at,y,z,1,0,0),/Folded/);
 const unindexed=g.toNonIndexed(),h2=bilateralWidthChart(unindexed,chart);close(h2(y,z)!/scale,h(y,z)!/scale);
 assert.throws(()=>bilateralWidthChart(g,{...chart,y0:4*scale}),/No valid/);
 assert.throws(()=>bilateralWidthChart(g,{...chart,step:0}),/Invalid/);
 g.dispose();unindexed.dispose();
}
console.log('Supported stationary edits: independent wedge, mirrored sheets, air clearance, normals and folds at three scales');
