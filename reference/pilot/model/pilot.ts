import {travelUpperGroom} from './upper-temple-groom';
import {authoredTemple} from './temporal-rest';
import { Float32BufferAttribute, Matrix4, MeshStandardMaterial, Skeleton, SkinnedMesh } from "three";
import { task } from "clay";
import * as s from "clay/modeling";
import { skeleton } from "../pose/bones";
import { buildCoat, coatChains } from "../cloth/coat";
import { figureOf } from "./figure";
import { buildHair, hairChains } from "./hair";
import { buildHead, shadeFace } from "./head";
import { buildPistol } from "../cloth/holster";
import { buildLegs } from "../cloth/legs";
import { pilotClips } from "../motion/moves";
import { HEAD, buildRig, kneeChains } from "../pose/rig";
import { Sculpt } from "../../../base/model/sculpt";
import {localSectionSculpt} from "../../../base/model/local-section-sculpt";
import cervical from "../profile/pilot-cervical-cage.json";
import form from "../profile/pilot-form.json";
import { shadeIn } from "./shade";
import { buildTorso } from "../cloth/torso";

/** The parts to build. Leave some out for a quick bake while working on one. */
const PARTS = ["torso", "legs", "coat", "head", "hair"];

/** The pilot: her bones, the parts that hang on them, and her clips. */
export default async function bake(): Promise<s.ModelWithAnimations> {
    s.units("m");
    const { root, bones } = skeleton();
    const rig = buildRig(root, bones, [...coatChains(), ...hairChains(), ...kneeChains()]), fig = figureOf(rig);
    const torso = new Sculpt(rig.segments), legs = new Sculpt(rig.segments), coat = new Sculpt(rig.segments), face = new Sculpt(rig.segments), hair = new Sculpt(rig.segments), roots = new Sculpt(rig.segments), pistol = new Sculpt(rig.segments);
    if (PARTS.includes("torso")) { await buildTorso(rig, fig, torso); }
    if (PARTS.includes("legs")) { await buildLegs(rig, fig, legs); await buildPistol(rig, fig, pistol); }
    if (PARTS.includes("coat")) { await buildCoat(rig, fig, coat); }
    if (PARTS.includes("head")) { await buildHead(rig, face, roots); }
    if (PARTS.includes("hair")) { await buildHair(rig, hair); }
    const nape=localSectionSculpt(cervical);
    // Shared physical nape/jaw junction, excluding pinna, collar, hair, and all
    // facial optics. Preserve UV, weight and index, including authored seams.
    for(const piece of [face,torso])for(let i=0;i<piece.alpha.length;i++){
        const k=i*3,x=piece.position[k],y=piece.position[k+1],z=piece.position[k+2];
        if(y<=cervical.rows[0][0]||y>=cervical.rows.at(-1)![0]||z>=cervical.depthBlend[0]||piece.alpha[i]>=.25||piece===face&&piece.uv[i*2]>=200)continue;
        const q=nape(x,y,z);piece.position[k]=q[0];piece.position[k+2]=q[2];
        const e=.00001,dx=nape(x+e,y,z),dy=nape(x,y+e,z),dz=nape(x,y,z+e),ax=(dx[0]-q[0])/e,ay=(dy[0]-q[0])/e,az=(dz[0]-q[0])/e,bx=(dx[2]-q[2])/e,by=(dy[2]-q[2])/e,bz=(dz[2]-q[2])/e;
        const nx=piece.normal[k],ny=piece.normal[k+1],nz=piece.normal[k+2];
        const a=bz*nx-bx*nz,b=(az*by-ay*bz)*nx+(ax*bz-az*bx)*ny+(ay*bx-ax*by)*nz,c=-az*nx+ax*nz,l=Math.hypot(a,b,c)||1;
        piece.normal[k]=a/l;piece.normal[k+1]=b/l;piece.normal[k+2]=c/l;
    }
    // Sculpt.geometry orders unique indices by first use. Preserve original skin
    // openness, not a guessed tint, before baking the optional groom shadow.
    // Grown hair can shade the rear neck, but those baked strands should
    // not remain when diagnosing the bare head. The real neck is a different
    // skin mesh below the skull, with a small light plane behind the collar.
    const intrinsicTorso=new Float32Array(torso.alpha);
    const cleanTone=Float32Array.from(new Set(face.index),i=>face.alpha[i]);
    if (PARTS.includes("head") && PARTS.includes("hair")) { await shadeFace(face, hair); }
    // Her face stays clear: shade on it reads as dirt.
    await shadeIn([{ sculpt: coat, power: 1 }, { sculpt: legs, power: 0.8 }, { sculpt: torso, power: 0.8 }], [{ sculpt: coat, power: 1 }, { sculpt: torso, power: 1 }, { sculpt: legs, power: 1 }, { sculpt: hair, power: 0.6 }]);

    // The scalp, hair sheets and their roots share the same stationary
    // sculpt. Apply it after drawing/material binding, not in a camera shader.
    for(const piece of [face,hair,roots])for(let i=0;i<piece.position.length;i+=3){
        const v=piece.position,n=piece.normal,[q,m]=authoredTemple.frame(v[i],v[i+1],v[i+2],n[i],n[i+1],n[i+2]);
        for(let k=0;k<3;k++){v[i+k]=q[k];n[i+k]=m[k];}
    }
    travelUpperGroom(hair);
    const joints = new Skeleton(rig.joints, rig.inverses), parts: [string, Sculpt][] = [["Torso", torso], ["Legs", legs], ["Coat", coat], ["Face", face], ["Hair", hair], ["Temporal roots",roots], ["Pistol", pistol]];
    for (const [name, sculpt] of parts) {
        if (sculpt.triangles === 0) { continue; }
        const material = new MeshStandardMaterial({ vertexColors: true });
        material.name = name;
        const mesh = new SkinnedMesh(sculpt.geometry(true), material);
        if(sculpt===face)mesh.geometry.setAttribute("skinToneUncovered",new Float32BufferAttribute(cleanTone,1));
        if(sculpt===torso){
            const a=Float32Array.from(new Set(torso.index),i=>{const [x,y,z]=torso.position.slice(i*3,i*3+3),raw=intrinsicTorso[i],ns=form.napeShadow;
              if(raw>=.25||y<1.401||z>-.019||Math.abs(x)>.057)return torso.alpha[i];
              const s=(a:number,b:number,n:number)=>{let t=Math.min(1,Math.max(0,(n-a)/(b-a)));return t*t*(3-2*t);};
              const arch=ns.neckCrescentBase+ns.neckCrescentRise*Math.exp(-((x/ns.neckCenterSpan)**2));
              const region=s(-.011,-.029,z)*s(1.401,1.425,y)*s(.061,.037,Math.abs(x));
              const open=.135+.082*s(arch+.005,arch-.005,y);
              return torso.alpha[i]*(1-region)+open*region;});
            mesh.geometry.setAttribute("skinToneUncovered",new Float32BufferAttribute(a,1));
        }
        mesh.name = name;
        root.add(mesh);
        mesh.bind(joints, new Matrix4());
        console.log(name, sculpt.triangles);
        await task.wait();
    }
    rig.bones.get("Head")!.scale.setScalar(HEAD);
    root.name = "Pilot";
    return { root, animations: await pilotClips(rig) };
}
