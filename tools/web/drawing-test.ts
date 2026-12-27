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
