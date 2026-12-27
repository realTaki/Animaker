import assert from "node:assert/strict";
import { Object3D,Mesh,BufferGeometry,Float32BufferAttribute,Quaternion,Vector3,ShaderMaterial,Texture } from "three";
import {Face} from "../../reference/pilot/drawing/face";
import {makeDrawingMaterials,pilotDrawing} from "../../reference/pilot/drawing/toon";
import {makeSurfaceEyes} from "../../base/drawing/view-eye";
import {makeTurnLattice} from "../../base/drawing/turn-lattice";
// Detached rigs in the same tick: no shared uniform state or fixed model/eye names.
const stage=new Object3D(),cameraRig=new Object3D(),cam=new Object3D();
stage.add(cameraRig);cameraRig.position.z=3;cameraRig.add(cam);
const head=(x:number)=>{const body=new Object3D(),joint=new Object3D();body.position.x=x;stage.add(body);body.add(joint);
 return {body,joint,f:new Face(joint,body,{metresPerUnit:.001,centre:new Vector3(0,.015,0),axes:new Quaternion()})};};
const A=head(0),B=head(.13);const aa=makeDrawingMaterials(A.f,pilotDrawing),bb=makeDrawingMaterials(B.f,{...pilotDrawing,eyeWindow:[1465,1529]});
A.f.onYaw=aa.setYaw;B.f.onYaw=bb.setYaw;A.joint.rotation.y=.6;B.joint.rotation.y=-.7;stage.updateMatrixWorld(true);
A.f.update(cam,0); B.f.update(cam,0);
assert(A.f.uniforms.uSide.value<0 && B.f.uniforms.uSide.value>0);
assert.notEqual(aa.fitted.uniforms.uTurnBasis.value.x,bb.fitted.uniforms.uTurnBasis.value.x);
assert.notEqual(aa.measuredEyes.uniforms.uNearIris,bb.measuredEyes.uniforms.uNearIris);
const g=new BufferGeometry();g.setAttribute('position',new Float32BufferAttribute([0,0,0,.1,0,.1,0,.1,0],3));const m=new Mesh(g);A.body.add(m);
const skin=aa.toonFace(A.f),line=aa.dress(m,skin,"face");
for(const key of ["uMiddle","uAcross","uAhead","uTurnGain","uTurnGrid","uHairGrid","uLatticeTurn"])
 assert.equal(skin.uniforms[key],(line.material as ShaderMaterial).uniforms[key],key);
assert.notEqual(skin.uniforms.uSide,bb.toonFace(B.f).uniforms.uSide);
const invalid=structuredClone(pilotDrawing.eyes);invalid[0].near.iris[3]=0;
assert.throws(()=>makeSurfaceEyes(invalid));assert.throws(()=>makeTurnLattice({...pilotDrawing.faceGrid,rg:'bad'}));
const old=B.f.uniforms.uSide.value;A.joint.rotation.y=-.3;A.f.update(cam,0);assert.equal(old,B.f.uniforms.uSide.value);
assert.throws(()=>aa.setYaw(NaN));
aa.dispose();bb.dispose();g.dispose();skin.dispose();
console.log("two independent head frames; signed near/far and shared fill/hull passed");

const samples=structuredClone(pilotDrawing.eyes.slice(0,2));
for(const which of ["near","far"] as const){delete samples[1][which].upper;delete samples[1][which].lower;}
const sparse=makeSurfaceEyes(samples);
for(const yaw of [0,7,14,22,23]){sparse.update(yaw);
 for(const who of ["Near","Far"] as const){const hi=sparse.uniforms[`u${who}Upper`].value,lo=sparse.uniforms[`u${who}Lower`].value,ap=sparse.uniforms[`u${who}Rim`].value;
 assert(hi.y>lo.y && hi.z>lo.z);assert(Math.abs(hi.y-ap.y)<Math.abs(ap.y-ap.w)+5);}
}

// Rest pigments live in a chart, not on the camera or on the final head raster.
const {chartPaint}=await import('../../base/drawing/chart-strokes');
const blob=chartPaint([],[{boundary:[[-1,-1],[1,-1],[1,1],[-1,1]],color:[.41,.61,.81],opacity:1,feather:.04}]);
assert.deepEqual(blob(2,0),[1,1,1]);assert.deepEqual(blob(0,0).map(x=>x.toFixed(2)),['0.41','0.61','0.81']);
const {irisMeridian}=await import('../../base/drawing/iris-paint');
const chart={startY:.1,endY:-.9,lowerWidth:1.5,lowerOffset:-.15};
assert.deepEqual(irisMeridian(.6,.4,chart),[.6,.4]);assert(Math.abs(irisMeridian(1.35,-1,chart)[0]-1)<1e-8);
const {controlField,evaluateCage}=await import('../../base/model/editable-cage');
const cv=[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
const cq={vertices:cv,faces:[[0,3,2,1],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[3,0,4,7]],loops:{}};
const field=controlField(cq,1,cv.map(([x,y,z])=>[x+2*y+3*z,1]));
const body=evaluateCage(cq,1);
assert.equal(field.length,body.vertices.length);for(let i=0;i<field.length;i++){const [x,y,z]=body.vertices[i];assert(Math.abs(field[i][0]-(x+2*y+3*z))<1.e-10);assert(Math.abs(field[i][1]-1)<1.e-10);}
const {atlasField}=await import('../../base/drawing/rest-field');
const atlas=atlasField({bounds:[[0,0,0],[1,1,1]],shape:[2,2,2],coefficients:[-1,-.5,-.1,0,.1,.4,.75,1]});
assert.equal(atlas.value[0],0);assert.equal(atlas.value[7],255);assert.deepEqual([atlas.width,atlas.height], [2,4]);


const {irisPaint,irisMarks}=await import('../../base/drawing/iris-paint');
const ib={glints:[],pool:[0,0,1,1,0],poolColor:[1,1,1],pupil:[0,0,.1,.1]};
const ip={upper:[.3,.4,.5],lower:[.3,.4,.5],pupil:[.1,.1,.1],limbus:[.1,.1,.1],sclera:[1,1,1],scleraShade:[.9,.9,.9]};
const marked={...ib,markings:{paths:[],regions:[{boundary:[[.15,-.19],[.6,-.19],[.6,.19],[.15,.19]],color:[.4,.65,.8],opacity:1,feather:.01}]}};
assert.equal(irisMarks(ib),null);assert.equal(irisMarks(marked),irisMarks(marked));
const cleanRGB=irisPaint(.35,0,ip,ib), markedRGB=irisPaint(.35,0,ip,marked);
assert(markedRGB.every((v,i)=>v<cleanRGB[i]));assert.deepEqual(irisPaint(1.3,0,ip,ib),irisPaint(1.3,0,ip,marked));

// A sculpt is allowed to move the finished globe. The neutral skin and every
// closure key must move with it, but an open calligraphic mark is not restamped.
const {opticDisk}=await import('../../base/model/optic-loops');
const {wrapFinalCornea}=await import('../../base/model/corneal-wrap');
const circle=(s:number):[number,number]=>[.012*Math.cos(s*2*Math.PI),.008*Math.sin(s*2*Math.PI)];
const masterDisk=opticDisk(1,4,20,[0,0],circle,()=>0,(x,y)=>[x,y]);
const seatedDisk=masterDisk.clone();seatedDisk.translate(.002,0,.001);
function triFixture(role:string){const geom=new BufferGeometry();
 geom.setAttribute('position',new Float32BufferAttribute([0,0,0,.001,0,0,0,.001,0],3));
 geom.morphAttributes.position=[geom.getAttribute('position').clone()];
 const obj=new Mesh(geom);obj.userData.role=role;return obj;
}
const cover=triFixture('Upper eyelid skin'),pen=triFixture('Physical tapered upper lash');
wrapFinalCornea(masterDisk,seatedDisk,[cover,pen],20,{skinClearance:.00045,inkClearance:.0007,extrapolate:.002});
assert(Math.abs(cover.geometry.getAttribute('position').getX(0)-.002)<1e-7);
assert(Math.abs(cover.geometry.morphAttributes.position[0].getZ(0)-.00145)<1e-7);
assert.equal(pen.geometry.getAttribute('position').getX(0),0);
assert(Math.abs(pen.geometry.morphAttributes.position[0].getZ(0)-.0017)<1e-7);
