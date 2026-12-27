import headSections from "../profile/pilot-head-sections.json";
import {headCage} from "../../../base/model/head-cage";
import cranial from "../profile/pilot-cranial-cage.json";
import pinna from "../profile/pilot-pinna-cage.json";
import {earField,auriclePatch,auricleCreases,temporalUndercoat,pinnaRelief} from "../../../base/model/auricle";
import form from "../profile/pilot-form.json";
import { roundChin, vaultRest } from "../../../base/model/shape-forms";
import { Color, Vector3 } from "three";
import { task } from "clay";
import { HAIR, SKIN, tone } from "../drawing/toon";
import { Field, carve, join, melt } from "../../../base/model/form";
import { attach, on, quick, toward } from "./kit";
import { Rig } from "../pose/rig";
import { Sculpt, Stamp, clamp, mix, smoothstep } from "../../../base/model/sculpt";

/** Her head without hair. The neutral asset shares its skull with the fixed physical optics; the optional directed study paints on this same head. */

/** The head is described at the heights it was first drawn at, chin at 1.405 m. It stands this much higher. The head bone then enlarges it (`HEAD` in rig.ts). */
export const LIFT = 0.038;
/** Skin round nose and mouth, and the warmer cheeks and temples. The shader brightens both by a fifth. */
const PALE = new Color(0xe8d3c5), ROSY = new Color(0xe5cec1);

// Her head, chin to crown: height, half width, face, back of the head, where it is widest from front to back, and how boxy the front half is (2 is an
// ellipse). Measured from the turnaround. Jaw and chin are the drawn line; the cranium lies 14 mm or more inside the outside of the drawn hair. Across the
// eyes the face is almost a flat plane that turns away at the temples, as faces are drawn, so that the far eye keeps its width when she turns.
const SKULL=headSections.skull;
const temple = quick(SKULL, 1), brow = quick(SKULL, 2), behind = quick(SKULL, 3), middle = quick(SKULL, 4), boxy = quick(SKULL, 5);
const LOWEST = SKULL[0][0], HIGHEST = SKULL[SKULL.length - 1][0];
// Her profile from under the lower lip to the bridge of the nose, height and how far forward, traced from the side drawing; and how wide nose and lips are there.
const PROFILE=headSections.profile;
const profile = quick(PROFILE, 1), breadth = quick(PROFILE, 2);
/** How far nose and lips stand out from the plain egg of her face. */
export function snout(ax: number, y: number): number {
    if (y < PROFILE[0][0] || y > PROFILE[PROFILE.length - 1][0]) { return 0; }
    const q = ax / breadth(y);
    return q >= 1 ? 0 : Math.max(0, profile(y) - brow(y)) * (1 - q * q) * (1 - q * q);
}

/** Shade lies under her jaw as in the side drawing: below this height, for each place from the back to the front. */
const shaded = quick([
    [-0.0542, 1.4580], [-0.0185, 1.4562], [-0.0051, 1.4535], [0.0038, 1.4473], [0.0127, 1.4401], [0.0217, 1.4321], [0.0261, 1.4276], [0.0306, 1.4232], [0.0351, 1.4196], [0.0404, 1.4156], [0.0458, 1.4126], [0.0494, 1.4112], [0.0529, 1.4080], [0.0565, 1.4009], [0.0797, 1.3777]
], 1);

/** The middle of her ear: out, up, forward. */
const EAR=new Vector3(...form.ear.center);
const EAR_FLARE=form.ear.flare;
const earColours={deep:new Color(pinna.paint.recess),high:new Color(pinna.paint.ridge),wall:new Color(pinna.paint.shadow)};
const ear:Field=(ax,y,z)=>earField(form.ear,ax,y,z);
/** In the head's own heights: `LIFT` below where it stands. */
const cage=headCage(cranial);
const uncaged: Field = (xx, yyIn, zz) => {
    const [x,y,depth]=vaultRest(xx,yyIn,zz,LOWEST,HIGHEST,form.vault);
    const z = depth > 0.03 ? depth - snout(Math.abs(x), y) * smoothstep(0.03, 0.05, depth) : depth;
    const yy = clamp(y, LOWEST, HIGHEST), ax = Math.abs(x), w = temple(yy), z0 = middle(yy), q = z - z0, d = q > 0 ? brow(yy) - z0 : z0 - behind(yy);
    const e = q > 0 ? boxy(yy) : 2, a = ax / w, b = Math.abs(q) / d, l = Math.pow(Math.pow(a, e) + Math.pow(b, e), 1 / e);
    let out = -Math.min(w, d);
    if (l > 1e-4) { out = (l - 1) / Math.max(1e-6, Math.pow(l, 1 - e) * Math.hypot(Math.pow(a, e - 1) / w, Math.pow(b, e - 1) / d)); }
    if (y !== yy) { const o = Math.max(0, out); out = Math.sqrt(o * o + (y - yy) * (y - yy)); }
    return out;
};
const bare:Field=(x,y,z)=>uncaged(...cage.inverse(x,y,z));
const egg: Field = (x, y, z) => melt(bare(x, y, z), ear(Math.abs(x), y, z), 0.004);

/** Her head where it stands in the bound pose, before the head bone enlarges it. Hair is laid over this. */
export const skull: Field = (x, y, z) => egg(x, y - LIFT, z);

export async function buildHead(rig: Rig, face: Sculpt, roots: Sculpt): Promise<void> {
    const j = (name: string): number => { const k = rig.id.get(name); if (k === undefined) { throw new Error("no joint " + name); } return k; }, n = new Vector3();
    const HEART = new Vector3(0, 1.480, -0.060);
    // Her ears are meshed finer, so that their rims come out smooth, and only stuck into the head. Their points carry u = 1.
    const plain = await carve(uncaged, new Vector3(-0.10, 1.39, -0.12), new Vector3(0.10, 1.635, 0.11), 0.0026), ears: Stamp[] = [], pinnaLines:Stamp[]=[];
    for (const side of [1, -1]) {
        const one = auriclePatch(form.ear,pinna,side as 1|-1);
        for (let i = 0; i < one.uv.length; i += 2) { one.uv[i] = 1; }
        ears.push(one);pinnaLines.push(auricleCreases(one,form.ear,side as 1|-1,pinna.strokes));
    }
    for(let i=0;i<plain.position.length;i+=3){
        const [x,y]=roundChin(plain.position[i],plain.position[i+1],plain.position[i+2],LOWEST,form.jaw);
        plain.position[i]=x;plain.position[i+1]=y;
    }
    const mask = join([plain, ...ears]);
    for (let i = 1; i < mask.position.length; i += 3) { mask.position[i] += LIFT; }
    const first=face.position.length;
    attach(face, mask, PALE, on(j("Head")), (p) => {
        // Heights as the head was drawn. They are what the face shader measures in.
        const y = p.y - LIFT, ax = Math.abs(p.x);
        const front = smoothstep(0.010, 0.040, p.z), eared = p.u === 1;
        // Faces are lit kindly: this tone is lit from wherever it is seen. A little less of it is the shade under the jaw, whose edge the face shader cuts
        // where it is half way. Round the root of her ear a little more of it keeps the outline off (`ink` in toon.ts).
        const rooted = !eared && y > 1.466 && ear(ax, y, p.z) < 0.003;
        const ns=form.napeShadow,rear=smoothstep(-ns.startZ,-ns.fullZ,-p.z),crownOfNape=ns.sideBlendMm+(ns.liftMm-ns.sideBlendMm)*Math.exp(-((ax/(ns.middleSpanMm*.001))**2));
        const cut=shaded(p.z)+rear*crownOfNape*.001;
        p.a = tone(SKIN, rooted ? 0.87 : eared ? 0.80 : 0.80 - 0.03 * clamp(0.5 + 125 * (cut - y), 0, 1));
        toward(p, ROSY, eared ? 0.5 : Math.max(1 - front, smoothstep(0.15, 1.10, Math.hypot(ax / 0.060, (y - 1.450) / 0.070))));
        // Her features are drawn flat from the front, in millimetres. The back of her head lies far above or below them.
        p.u = p.x * 1000;
        p.v = p.z < 0 ? (y < 1.45 ? 0 : 3000) : y * 1000;
        if (eared) {
            // Her ear is drawn flat from the side, in millimetres forward of its middle, from 300 up. The side toward her head goes on past the rim, where nothing is drawn.
            const across = (p.z - EAR.z) * 1000, outside = p.nx * Math.sign(p.x) + EAR_FLARE * p.nz > 0;
            p.u = 300 + (outside ? across : -45 - across);
            p.v = y * 1000;
            const v=(y-EAR.y)/form.ear.height,u=(p.z-EAR.z+form.ear.lean*(y-EAR.y))/form.ear.width;
            const relief=pinnaRelief(u,v,pinna),facing=p.nx*Math.sign(p.x)+EAR_FLARE*p.nz,outer=smoothstep(-.10,.40,facing);
            toward(p,earColours.deep,outer*relief.cup*pinna.paint.coreStrength);
            toward(p,earColours.high,outer*relief.ridge*.37);
            const crease=outer*relief.cup*(1-relief.ridge);
            // A connected conchal wall receives a broad warm half-tone and
            // the roll above it stays light. This shade follows the local
            // *physical* relief slope, including the superior crus, rather
            // than outlining a pink decorative ellipse.
            const du=(pinnaRelief(u+.025,v,pinna).mm-pinnaRelief(u-.025,v,pinna).mm)/.05;
            const dv=(pinnaRelief(u,v+.025,pinna).mm-pinnaRelief(u,v-.025,pinna).mm)/.05;
            const rake=clamp((du*pinna.paint.wallSlope[0]+dv*pinna.paint.wallSlope[1])*.58,0,1);
            const interior=(1-smoothstep(.53,.85,Math.hypot(u,v)))*outer;
            const wall=clamp(crease*pinna.paint.strokeStrength+interior*rake*pinna.paint.wallFalloff,0,.9);
            toward(p,earColours.wall,wall);
            // Slightly cooler rear cartilage and lobule contact. Not a
            // projected ring: changing the character's real fold moves this.
            const rear=(1-outer)*smoothstep(.25,-.40,v);
            toward(p,earColours.deep,.56*rear);p.a=tone(SKIN,.80-.03*rear);
        }
        // Light sweeps over a face as over an egg, not over every hollow.
        n.set(p.x, y, p.z).sub(HEART).normalize();
        // Not the hollow under the chin.
        const k = 0.90 * front * smoothstep(-0.92, -0.55, p.ny);
        n.set(mix(p.nx, n.x, k), mix(p.ny, n.y, k), mix(p.nz, n.z, k)).normalize();
        p.nx = n.x; p.ny = n.y; p.nz = n.z;
    });
    // Deform vertices after assigning persistent reference UV and bind arrays.
    // The cage can change every frame of the authored shape without remeshing
    // the neutral triangles. Pinna remains a separate anchored region.
    for(let i=first;i<first+plain.position.length;i+=3){
      const x=face.position[i],y=face.position[i+1]-LIFT,z=face.position[i+2],t=cage.forward(x,y,z);
      face.position[i]=t[0];face.position[i+1]=t[1]+LIFT;face.position[i+2]=t[2];
      const m=cage.normal(x,y,z,face.normal[i],face.normal[i+1],face.normal[i+2]);face.normal[i]=m[0];face.normal[i+1]=m[1];face.normal[i+2]=m[2];}
    for(const line of pinnaLines){
      for(let i=1;i<line.position.length;i+=3)line.position[i]+=LIFT;
      attach(face,line,new Color(pinna.strokesColor),on(j("Head")),p=>{p.a=tone(SKIN,.82);p.u=379;p.v=(p.y-LIFT)*1000;});
    }
    for(const sign of [-1,1]){
        const cap=temporalUndercoat(form.ear,sign,form.temporalHair);
        for(let k=1;k<cap.position.length;k+=3)cap.position[k]+=LIFT;
        attach(roots,cap,new Color(0x3b405d),on(j("Head")),p=>{
            p.a=tone(HAIR,.90);p.u=460;p.v=(p.y-LIFT)*1000;
        });
    }
    await task.wait();
}

/** How far the shade of her hair reaches past it on her skin, and the squares it is worked out on, in metres. */
const REACH = 0.0040, SQUARE = 0.0008;

/** The hair in front of her face throws a clear shade beside it, as drawn round the locks of the fringe. Call it when both are built. */
export async function shadeFace(face: Sculpt, hair: Sculpt): Promise<void> {
    // The hair seen from the front: how far forward it comes over each square.
    const left = -0.09, low = 1.440 + LIFT, wide = 226, high = 210, ahead = new Float32Array(wide * high).fill(-1), at = hair.position, index = hair.index;
    for (let t = 0; t < index.length; t += 3) {
        if (t % 30000 === 0) { await task.wait(); }
        const a = index[t] * 3, b = index[t + 1] * 3, c = index[t + 2] * 3, ax = (at[a] - left) / SQUARE, ay = (at[a + 1] - low) / SQUARE;
        const ux = (at[b] - left) / SQUARE - ax, uy = (at[b + 1] - low) / SQUARE - ay, vx = (at[c] - left) / SQUARE - ax, vy = (at[c + 1] - low) / SQUARE - ay, area = ux * vy - uy * vx;
        if (Math.abs(area) < 1e-6) { continue; }
        const x1 = Math.min(wide - 1, Math.floor(ax + Math.max(0, ux, vx))), y1 = Math.min(high - 1, Math.floor(ay + Math.max(0, uy, vy)));
        for (let y = Math.max(0, Math.ceil(ay + Math.min(0, uy, vy))); y <= y1; y++) {
            for (let x = Math.max(0, Math.ceil(ax + Math.min(0, ux, vx))); x <= x1; x++) {
                const p = ((x - ax) * vy - (y - ay) * vx) / area, q = (ux * (y - ay) - uy * (x - ax)) / area;
                if (p >= 0 && q >= 0 && p + q <= 1) { ahead[y * wide + x] = Math.max(ahead[y * wide + x], at[a + 2] + (at[b + 2] - at[a + 2]) * p + (at[c + 2] - at[a + 2]) * q); }
            }
        }
    }
    const skin = face.position, far = Math.ceil(2 * REACH / SQUARE);
    for (let i = 0; i < face.alpha.length; i++) {
        if (i % 3000 === 0) { await task.wait(); }
        const x = (skin[i * 3] - left) / SQUARE, y = (skin[i * 3 + 1] - low) / SQUARE, z = skin[i * 3 + 2], open = face.alpha[i] * 4;
        if (z < 0.044 || y < 0 || y > high || open > 0.801) { continue; }
        let near = 2 * REACH / SQUARE;
        for (let v = Math.max(0, Math.floor(y) - far); v <= Math.min(high - 1, y + far); v++) {
            for (let u = Math.max(0, Math.floor(x) - far); u <= Math.min(wide - 1, x + far); u++) { if (ahead[v * wide + u] > z) { near = Math.min(near, Math.hypot(u - x, v - y)); } }
        }
        // Half way where the shade ends. None on her temples and the sides of her cheeks: seen from the side they lie open.
        face.alpha[i] = Math.min(open, 0.80 - 0.03 * (1 - near * SQUARE / (2 * REACH)) * smoothstep(0.044, 0.056, z) * smoothstep(0.060, 0.054, Math.abs(skin[i * 3]))) / 4;
    }
}
