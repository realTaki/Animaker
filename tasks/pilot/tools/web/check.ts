import {PILOT_PROJECTION} from "../../profile/pilot-projection";
import { portableScene, skinTuple } from "./export-safety";
import "./guide-test";
import "./drawing-test";
import { eyeProjectionGLSL, lowerContourGLSL } from "../../../../base/drawing/face-projection";
import assert from "node:assert/strict";
import { Mesh, Bone, SkinnedMesh } from "three";
import bake from "../../model/pilot";
const { root, animations } = await bake();
// Another character can supply different landmarks and angular intervals.
const alternate = { ...PILOT_PROJECTION, farEye: { ...PILOT_PROJECTION.farEye, insetMm: 7.25 },
    lowerFace: { ...PILOT_PROJECTION.lowerFace, lateralMm: 4.5 } };
assert.notEqual(eyeProjectionGLSL(alternate),eyeProjectionGLSL(PILOT_PROJECTION));
assert.notEqual(lowerContourGLSL(alternate),lowerContourGLSL(PILOT_PROJECTION));
assert.throws(() => eyeProjectionGLSL({ ...PILOT_PROJECTION,
    farEye: { ...PILOT_PROJECTION.farEye, retireBy: 0.20 } }));
let triangles = 0,
    bones = 0,
    meshes = 0;
root.traverse((o) => {
    if (o instanceof Bone) bones++;
    if (!(o instanceof Mesh)) return;
    meshes++;
    const g = o.geometry,
        n = g.attributes.position.count;
    for (const [name, a] of Object.entries(g.attributes)) {
        assert.equal(a.count, n, o.name + " " + name + " count");
        assert(a.array.every(Number.isFinite), o.name + " " + name + " finite");
    }
    assert(g.index.array.every((n0: number) => Number.isInteger(n0) && n0 >= 0 && n0 < n));
    assert(o instanceof SkinnedMesh);
    const weights = g.attributes.skinWeight;
    for (let i=0; i<weights.count; i++) {
        assert(Math.abs(weights.getX(i)+weights.getY(i)+weights.getZ(i)+weights.getW(i)-1)<1e-5);
    }
    triangles += g.index.count / 3;
});
assert.equal(bones, 158);
assert.equal(meshes, 7);
assert.equal(new Set(animations.map((c) => c.name)).size, 29);
for (const c of animations) {
    assert(c.validate(), c.name);
    assert(c.duration > 0);
}
const geo = (root.getObjectByName("Face") as Mesh).geometry;
// Sculpt resolution may legitimately change when designing the auricle. Verify
// its provenance and plausible budget, rather than freezing the old egg topology.
const coord=geo.getAttribute("uv");let pinna=0,undercoat=0;
for(let i=0;i<coord.count;i++){const u=coord.getX(i);if(u>210&&u<370)pinna++;if(u>420)throw Error("Groom geometry on the bare skin");}
const rootUV=(root.getObjectByName("Temporal roots") as Mesh).geometry.getAttribute("uv");
for(let i=0;i<rootUV.count;i++)if(rootUV.getX(i)>420)undercoat++;
assert(geo.getAttribute("skinToneUncovered").count===coord.count);
assert(pinna>1500 && undercoat>1500,"Ear and independent undercoat missing");
assert(geo.index!.count/3>43_000&&geo.index!.count/3<72_000);
assert(triangles>295_000&&triangles<345_000);
console.log(JSON.stringify({ meshes, triangles, bones, animations: animations.length, faceTriangles: geo.index!.count/3 }));

assert.deepEqual(skinTuple([1, 3, 1, 0], [0.25, 0.5, 0.25, 0], 4),
    { ids: [1, 3, 0, 0], amounts: [0.5, 0.5, 0, 0] });
assert.deepEqual(skinTuple([0, 1, 0, 0], [2, 6, 0, 0], 2).amounts, [0.25, 0.75, 0, 0]);
for (const w of [-1, NaN, Infinity, 0]) assert.throws(() => skinTuple([0,1,0,0], [w,0,0,0], 2));
assert.throws(() => skinTuple([3,0,0,0], [1,0,0,0], 2));

// Convert only at the end, on the disposable bake. The normal export and viewer
// must be able to use the native attributes up to this point.
const scene = portableScene(root, animations, new Map([["Hair", [0.1,0.1,0.1] as const]]));
assert.equal(scene.children.filter(o => o instanceof SkinnedMesh).length, meshes);
for (const part of scene.children) {
    if (!(part instanceof SkinnedMesh)) continue;
    const { color, drawing, skinIndex, skinWeight } = part.geometry.attributes;
    assert.notEqual(color, drawing);
    assert.equal(color.count, drawing.count);
    assert(color.array.every((v: number) => v >= 0 && v <= 1));
    for (let i = 0; i < skinWeight.count; i++) {
        const used = new Set<number>();
        let sum = 0;
        for (let c = 0; c < 4; c++) {
            const j = skinIndex.getComponent(i,c), w = skinWeight.getComponent(i,c);
            if (w === 0) continue;
            assert(w > 0 && !used.has(j) && j < part.skeleton.bones.length);
            used.add(j);
            sum += w;
        }
        assert(Math.abs(sum - 1) < 1e-6);
    }
}

// A fixed optical assembly must be deterministic, bilateral and finite even
// when its artist never supplies a camera, a hair guide or view-conditioned data.
const {makeFixedEyeStudy}=await import('../../adapters/model/fixed-eye');
const {orbitalPlane}=await import('../../../../base/model/orbital');
const plane=orbitalPlane({eyeY:0,verticalRadius:.1,innerX:.01,irisX:.02,outerX:.04,innerRetreat:.004,irisRetreat:.007,outerRetreat:.013,depthJoin:[0,.015]});
assert.equal(plane(.02,0,.06),plane(-.02,0,.06));assert.equal(plane(.02,0,-.04),0);
const optic=makeFixedEyeStudy({nasal:.01,temporal:.04,innerY:0,outerY:.001,upper:.009,lower:.008,bulge:.003,recess:.001,irisX:.025,irisY:0,irisWidth:.007,irisHeight:.009,lash:.002},()=>.05,plane);
const solids=optic.group.children.filter(m=>m.name==='Sclera and fixed iris');
assert.equal(solids.length,2); const P=(solids[0] as Mesh).geometry.getAttribute('position'),Q=(solids[1] as Mesh).geometry.getAttribute('position');
assert.equal(P.count,Q.count);for(let i=0;i<P.count;i++){assert(Math.abs(P.getX(i)+Q.getX(i))<1e-7);assert.equal(P.getY(i),Q.getY(i));assert.equal(P.getZ(i),Q.getZ(i));}
assert.equal(optic.group.children.filter(m=>m.name==='Scleral rim wall').length,4);
console.log('Fixed, closed optical pair: finite mirrored front/rear, rim walls, non-view support.');

// A simple overlaid, indexed mesh verifies the true front sampler (not an SDF).
const {triangleFront}=await import("../../adapters/model/triangle-surface");
const {BufferGeometry,Float32BufferAttribute}=await import("three");
const layers=new BufferGeometry();layers.setAttribute("position",new Float32BufferAttribute([-1,0,0,1,0,0,0,1,0,-1,0,.2,1,0,.2,0,1,.2],3));layers.setIndex([0,1,2,3,4,5]);
const probe=triangleFront(layers,()=>true,.1);assert(Math.abs(probe(0,.3)!-.2)<1e-6);assert.equal(probe(1.9,.3),null);
optic.setBlink(1);assert(optic.group.children.filter(o=>o.name==='Upper eyelid skin').every(o=>(o as Mesh).morphTargetInfluences![2]===1));optic.setBlink(0);

// Reseat only when a real anterior cheek/tarsal cross-section exists; retain
// the exact profile projection. Independent signs support asymmetric heads.
const {seatLateralOptic}=await import("../../../../base/model/lateral-seating");
for(const sign of [-1,1]){
 const fixture=new BufferGeometry();fixture.setAttribute("position",new Float32BufferAttribute([sign*.056,0,.06,sign*.037,0,.06,sign*.01,0,.06],3));
 const a=fixture.getAttribute("position"),y=a.getY(0),z=a.getZ(0);
 seatLateralOptic((u)=>u<.05?.06:.02,{run:.025,rise:1,clearance:.0003,profileClearance:.0002},sign)(fixture);
 assert(sign*a.getX(0)>.048&&sign*a.getX(0)<.050);assert.equal(a.getY(0),y);assert.equal(a.getZ(0),z);
 assert(Math.abs(sign*a.getX(1)-.037)<1.e-7);assert(Math.abs(sign*a.getX(2)-.010)<1.e-7);
}

// One bilateral ring field corrects the *rest* volume, independent of viewer.
const {headCage}=await import("../../../../base/model/head-cage");
const cx=headCage({restY:[0,1],centerZ:[0,0,0,0],radialMm:[[0,0,0,0],[2,4,5,3],[3,2,2,0],[0,0,0,0]]});
const moved=cx.forward(.19,.45,.12),mirrored=cx.forward(-.19,.45,.12);
assert(Math.abs(moved[0]+mirrored[0])<1e-9);assert(Math.abs(moved[2]-mirrored[2])<1e-9);
assert(Math.hypot(...cx.inverse(...moved).map((x,i)=>x-[.19,.45,.12][i]))<1e-7);
assert.deepEqual(cx.forward(0,1,0),[0,1,0]);assert.deepEqual(cx.forward(0,0,0),[0,0,0]);

// Optical landmarks keep their IDs for depth sculpting and local subdivision:
// lower/upper canthus in the outer ring, same UVs whatever the 3D depth.
const {opticDisk,depthBrush}=await import('../../adapters/model/optic-loops');
const rim=(s:number):[number,number]=>[-.021*Math.cos(2*Math.PI*s),.012*Math.sin(2*Math.PI*s)];
for(const side of [-1,1]) {
 const d=opticDisk(side,4,32,[0,0],rim,(x,y)=>.08+2*x-y,(x,y)=>[x/.009,y/.011]);
 const t=opticDisk(side,4,32,[0,0],rim,(x,y)=>.07+x+y,(x,y)=>[x/.009,y/.011]);
 assert.deepEqual(d.index!.array,t.index!.array);assert.deepEqual(d.getAttribute('uv').array,t.getAttribute('uv').array);
 const p=d.getAttribute('position'),idx=d.index!;assert.equal(p.count,1+4*32);
 for(let j=0;j<idx.count;j+=3){const a=idx.getX(j),b=idx.getX(j+1),c=idx.getX(j+2);
  const area=(p.getX(b)-p.getX(a))*(p.getY(c)-p.getY(a))-(p.getY(b)-p.getY(a))*(p.getX(c)-p.getX(a));
  assert(area>1e-12,'ordered front optical graph has no backward triangles');}
}
const brush=depthBrush(Array.from({length:4},()=>[2,2,2,2]));
assert(Math.abs(brush(.3,.7)-.002)<1e-10);console.log('Explicit editable optical ring ID/UVs, projection orientation and control depth verified.');
