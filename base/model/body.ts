import {Vector3} from "three";
import {Field,ball,melt,slope,table} from "./form";
import {quick} from "./weights";
import type {Rig} from "../rig/humanoid";
import {clamp,mix,smoothstep} from "./sculpt";

type Pair=[number,number];
type XYZ=[number,number,number];
type Six=[number,number,number,number,number,number];
/** Neutral stylized humanoid profile: measured body cross sections and
 * independent anatomical anchors. Garment surfaces query the same body
 * volume as the skinned role; these measurements belong to the character. */
export type BodyProfile={
 torso:number[][];arm:number[][];leg:number[][];
 chest:[Six,Six];chestBlend:Pair;spineFurrow:Six;
 rimSearch:Pair;wristExtension:number;collar:XYZ;shoulderTip:XYZ;
 throat:XYZ;nape:XYZ;shoulderRadius:number;shoulderBlend:number;
 armBlend:number;neckRadii:Pair;neckBlend:number;coreArmBlend:number;
 spineLevels:number[];pitY:Pair;pitZ:Pair;clavicleX:Pair;clavicleY:Pair;clavicleShare:number;
};
export type Figure = {
    /** Trunk, shoulders, neck and both arms down to the wrists, melted together. */
    body: Field;
    /** The same without the arms. */
    core: Field;
    /** Moves a point to `out` metres outside `body`. */
    settle: (p: Vector3, out: number) => Vector3;
    /** Signed distance to the nearer arm, and how many metres down it from the shoulder joint. */
    arm: (x: number, y: number, z: number) => { gap: number; down: number };
    /** Where the joints of her left arm lie, bound: shoulder, elbow, wrist. The right one mirrors it. */
    shoulder: Vector3; elbow: Vector3; wrist: Vector3;
    /** A place on a leg: `side` 1 is her left. `a` runs round it, 0 in front and toward her left, `grow` metres outside the skin. */
    leg: (side: number, y: number, a: number, grow: number) => Vector3;
    /** The line down the middle of a leg at a height. */
    bone: (side: number, y: number) => Vector3;
};


export function createBody(profile:BodyProfile){
    const wide = quick(profile.torso, 1), fore = quick(profile.torso, 2), rear = quick(profile.torso, 3), mid = quick(profile.torso, 4);
    const LOWEST = profile.torso[0][0], HIGHEST = profile.torso[profile.torso.length-1][0];

    /** The trunk without arms, legs or neck. */
    const trunk: Field = (x, y, z) => {
        const yy = clamp(y, LOWEST, HIGHEST), w = wide(yy), z0 = mid(yy), q = z - z0, d = q > 0 ? fore(yy) : rear(yy);
        const a = x / w, b = q / d, l = Math.sqrt(a * a + b * b), g = Math.sqrt(a * a / (w * w) + b * b / (d * d));
        let out = g < 1e-6 ? -Math.min(w, d) : l * (l - 1) / g;
        if (y !== yy) { const o = Math.max(0, out); out = Math.sqrt(o * o + (y - yy) * (y - yy)) + Math.min(0, out); }
        const ax = Math.abs(x);
        out = melt(out, melt(ball(ax, y, z, ...profile.chest[0]), ball(ax, y, z, ...profile.chest[1]), profile.chestBlend[0]), profile.chestBlend[1]);
        // A soft furrow down the spine.
        if (q < 0) { out += profile.spineFurrow[0] * Math.exp(-(x * x) / profile.spineFurrow[1]) * smoothstep(profile.spineFurrow[2], profile.spineFurrow[3], y) * smoothstep(profile.spineFurrow[4], profile.spineFurrow[5], y); }
        return out;
    };

    /** Distance to a line between two points. Leaves how far along it is in `along`. */
    let along = 0;
    function limb(x: number, y: number, z: number, a: Vector3, b: Vector3): number {
        const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z, t = clamp(((x - a.x) * dx + (y - a.y) * dy + (z - a.z) * dz) / (dx * dx + dy * dy + dz * dz), 0, 1);
        along = t;
        return Math.hypot(x - a.x - dx * t, y - a.y - dy * t, z - a.z - dz * t);
    }

    const girth = quick(profile.arm, 1);
    /** The point `out` metres outside a solid, on the way `a` from its middle at a height. `a` is 0 in front and turns to her left. */
    function rim(a: number, y: number, out: number, body: Field = trunk): Vector3 {
        const s = Math.sin(a), c = Math.cos(a), z0 = mid(clamp(y, LOWEST, HIGHEST));
        let [lo,hi] = profile.rimSearch;
        for (let i = 0; i < 22; i++) { const m = (lo + hi) / 2; if (body(s * m, y, z0 + c * m) < 0) { lo = m; } else { hi = m; } }
        return new Vector3(s * (lo + out), y, z0 + c * (lo + out));
    }

    function figureOf(rig: Rig): Figure {
        const at = (name: string): Vector3 => rig.bones.get(name)!.getWorldPosition(new Vector3());
        const shoulder = at("upperarm_l"), elbow = at("lowerarm_l"), wrist = at("hand_l"), end = wrist.clone().addScaledVector(wrist.clone().sub(elbow).normalize(), profile.wristExtension);
        const UP = shoulder.distanceTo(elbow), LOW = elbow.distanceTo(end), collar = new Vector3(...profile.collar), tip = new Vector3(shoulder.x + profile.shoulderTip[0], shoulder.y + profile.shoulderTip[1], shoulder.z + profile.shoulderTip[2]);
        const throat = new Vector3(...profile.throat), nape = new Vector3(...profile.nape);
        let down = 0;
        const armOf = (x: number, y: number, z: number): number => {
            const a = limb(x, y, z, shoulder, elbow), ta = along, b = limb(x, y, z, elbow, end), tb = along;
            down = a < b ? ta * UP : UP + tb * LOW;
            return melt(a - girth(ta * UP), b - girth(UP + tb * LOW), profile.armBlend);
        };
        const core: Field = (x, y, z) => {
            const ax = Math.abs(x);
            let d = trunk(x, y, z);
            d = melt(d, limb(ax, y, z, collar, tip) - profile.shoulderRadius, profile.shoulderBlend);
            const n = limb(x, y, z, throat, nape);
            return melt(d, n - mix(profile.neckRadii[0], profile.neckRadii[1], smoothstep(0, 0.6, along)), profile.neckBlend);
        };
        const body: Field = (x, y, z) => melt(core(x, y, z), armOf(Math.abs(x), y, z), profile.coreArmBlend);
        const n = new Vector3();
        const settle = (p: Vector3, out: number): Vector3 => {
            const q = p.clone();
            for (let i = 0; i < 8; i++) { const h = body(q.x, q.y, q.z) - out; slope(body, q.x, q.y, q.z, n); q.addScaledVector(n, -h); }
            return q;
        };
        const hip = at("thigh_l"), knee = at("calf_l"), foot = at("foot_l");
        const bone = (side: number, y: number): Vector3 => {
            const p = y > knee.y ? knee.clone().lerp(hip, (y - knee.y) / (hip.y - knee.y)) : foot.clone().lerp(knee, (y - foot.y) / (knee.y - foot.y));
            p.x *= side;
            return p;
        };
        const leg = (side: number, y: number, a: number, grow: number): Vector3 => {
            const c = bone(side, y), s = Math.sin(a), f = Math.cos(a);
            return c.add(new Vector3(s * (table(profile.leg, y, 1) + grow) + side * table(profile.leg, y, 4), 0, f * (table(profile.leg, y, f > 0 ? 2 : 3) + grow)));
        };
        return { body, core, settle, arm: (x, y, z) => { const gap = armOf(Math.abs(x), y, z); return { gap, down }; }, shoulder, elbow, wrist, leg, bone };
    }

    /* ---------- which bones carry it ---------- */

    /** Weights of the skin, and of anything that lies tight on it, for a point of trunk, neck or arm. */
    function flesh(rig: Rig, f: Figure): (x: number, y: number, z: number, add: (bone: number, share: number) => void) => void {
        const j = (name: string): number => { const k = rig.id.get(name); if (k === undefined) { throw new Error("no joint " + name); } return k; };
        const spine = ["pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "Head"].map((s: string) => j(s)), levels = profile.spineLevels;
        const clav = [j("clavicle_l"), j("clavicle_r")], up = [j("upperarm_l"), j("upperarm_r")], low = [j("lowerarm_l"), j("lowerarm_r")], palm = [j("hand_l"), j("hand_r")];
        const UP = f.shoulder.distanceTo(f.elbow), WR = UP + f.elbow.distanceTo(f.wrist);
        return (x, y, z, add) => {
            const { gap, down } = f.arm(x, y, z), k = x >= 0 ? 0 : 1;
            // Behind the armpit the arm's pull fades over a wide band, or the cloth there folds over itself when she reaches forward.
            const pit = smoothstep(profile.pitY[0], profile.pitY[1], y) * smoothstep(profile.pitZ[0], profile.pitZ[1], z), share = smoothstep(mix(0.020, 0.056, pit), mix(-0.018, -0.034, pit), gap - f.core(x, y, z));
            const bent = smoothstep(UP - 0.028, UP + 0.028, down), wrist = smoothstep(WR - 0.012, WR + 0.015, down);
            add(up[k], share * (1 - bent)); add(low[k], share * bent * (1 - wrist)); add(palm[k], share * wrist);
            if (share > 0.999) { return; }
            const shoulder = smoothstep(profile.clavicleX[0], profile.clavicleX[1], Math.abs(x)) * smoothstep(profile.clavicleY[0], profile.clavicleY[1], y) * profile.clavicleShare;
            for (let i = 0; i < spine.length; i++) {
                const soft = i === 4 || i === 3 ? 0.028 : 0.045, from = i === 0 ? 1 : smoothstep(levels[i - 1] - soft, levels[i - 1] + soft, y), to = i === 5 ? 1 : 1 - smoothstep(levels[i] - soft, levels[i] + soft, y);
                add(spine[i], Math.min(from, to) * (1 - share) * (1 - shoulder));
            }
            add(clav[k], shoulder * (1 - share));
        };
    }
    return {trunk,girth,rim,figureOf,flesh};
}
