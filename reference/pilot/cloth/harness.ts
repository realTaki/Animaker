import { Color, Matrix4, Vector3 } from "three";
import { task } from "clay";
import * as s from "clay/modeling";
import { GEAR, tone } from "../drawing/toon";
import { Field, curve, shell, slope } from "../../../base/model/form";
import { Hang, TAU, attach, plain } from "../model/kit";
import { Sculpt, Stamp, centred, mix } from "../../../base/model/sculpt";

/** The harness over her top: a belt under the bust, a strap over each shoulder that cross at the back, and their buckles. */

const WEB = new Color(0x3b3e49);
const BELT = new Color(0x41424f);
const PLATE = new Color(0x555863);
const FRAME = new Color(0x34363f);
const GREY = new Color(0xa2a1ae);
/** Sheets of the drawing in `src/player/paint/torso.ts`: shoulder straps, and the belt. */
const STRAP_SHEET = 6, BELT_SHEET = 7;

/** Middle of the belt at a depth: it dips a little toward her back. */
function belt(z: number): number { return 1.1875 - (0.108 - z) * 0.065; }
const HIGH = 0.0255;
/** Where the top ends, a finger's breadth under the belt. */
export function bottom(z: number): number { return belt(z) - 0.0190; }

/** Middle of her left strap, from the belt at the back over the shoulder down to the belt at her side. It starts on the right: the straps cross. */
const PATH = [
    [-0.062, 1.176, -0.050], [-0.040, 1.222, -0.060], [0.002, 1.284, -0.068], [0.044, 1.342, -0.074], [0.072, 1.386, -0.064], [0.086, 1.408, -0.034], [0.095, 1.396, -0.002],
    [0.0995, 1.3735, 0.017], [0.1050, 1.345, 0.031], [0.1070, 1.320, 0.038], [0.1095, 1.295, 0.034], [0.1120, 1.270, 0.022], [0.110, 1.236, 0.008], [0.099, 1.205, -0.002], [0.095, 1.188, -0.005],
];
const WIDTH = 0.0230;

type Carry = (x: number, y: number, z: number, add: (bone: number, share: number) => void) => void;

/** A box with softened edges, its middle at the origin: width across, height up, depth toward the viewer. */
function block(name: string, wide: number, high: number, deep: number, soft: number): s.Part { return s.fillet(s.box(name, wide, deep, high), soft); }
/** Cuts a slot right through a block, `up` from its lower edge. */
function slot(part: s.Part, wide: number, high: number, up: number): void { s.cut(part, s.at(s.box("slot", wide, 0.03, high), { z: up })); }

type Hardware = { pad: Stamp; bar: Stamp; buckle: Stamp; ring: Stamp; keeper: Stamp; loop: Stamp; slider: Stamp; plate: Stamp };
function hardware(): Hardware {
    const made: Hardware[] = [];
    s.detail(8, () => {
        const buckle = block("buckle", 0.0275, 0.0250, 0.0050, 0.0012);
        slot(buckle, 0.0190, 0.0030, 0.0055); slot(buckle, 0.0190, 0.0030, 0.0160);
        const slider = block("slider", 0.0200, 0.0280, 0.0034, 0.0009);
        s.cut(slider, s.at(s.box("slot", 0.0040, 0.03, 0.0190), { x: -0.0045, z: 0.0045 }), s.at(s.box("slot", 0.0040, 0.03, 0.0190), { x: 0.0045, z: 0.0045 }));
        const w = 0.0165, h = 0.0068, ring = new s.Path([new Vector3(-w, 0, -h), new Vector3(w, 0, -h), new Vector3(w, 0, h), new Vector3(-w, 0, h)], true);
        made.push({
            pad: centred(block("pad", 0.0250, 0.0230, 0.0046, 0.0013)), bar: centred(block("bar", 0.0290, 0.0036, 0.0040, 0.0011)), buckle: centred(buckle), ring: centred(s.wire("ring", ring, { diameter: 0.0030, closed: true, fillet: 0.0040 })),
            keeper: centred(block("keeper", 0.0270, 0.0085, 0.0040, 0.0012)), loop: centred(block("loop", 0.0078, 0.0300, 0.0034, 0.0012)), slider: centred(slider), plate: centred(block("plate", 0.0360, 0.0400, 0.0044, 0.0016)),
        });
    });
    return made[0];
}

export async function buildHarness(to: Sculpt, cloth: Field, carry: Carry): Promise<void> {
    const hang: Hang = (x, y, z, _u, _v, load) => { carry(x, y, z, (b, k) => load.add(b, k)); }, n = new Vector3();
    /** Moves a point to `out` metres off the cloth. */
    const lay = (p: Vector3, out: number): Vector3 => {
        for (let i = 0; i < 7; i++) { const h = cloth(p.x, p.y, p.z) - out; slope(cloth, p.x, p.y, p.z, n); p.addScaledVector(n, -h); }
        return p;
    };
    const parts = hardware();
    await task.wait();
    /** Sets a hard piece on the cloth: where, which way is up on it, how far it stands off, and how far up from there its middle lies. It moves in one piece. */
    const put = (piece: Stamp, p: Vector3, up: Vector3, out: number, color: Color, shift = 0, upright = false): void => {
        const at = upright ? p.clone() : lay(p.clone(), out), face = slope(cloth, at.x, at.y, at.z, new Vector3());
        // What sits on the belt stands straight, as the belt does.
        if (upright) { face.setY(0).normalize(); at.addScaledVector(face, out); }
        const high = up.clone().addScaledVector(face, -up.dot(face)).normalize(), side = new Vector3().crossVectors(high, face);
        at.addScaledVector(high, shift);
        const place = new Matrix4().makeBasis(side, high, face).setPosition(at.x, at.y, at.z), whole: Stamp = { position: [], normal: [], uv: piece.uv.slice(), index: piece.index.slice() }, q = new Vector3();
        for (let i = 0; i < piece.position.length; i += 3) {
            q.fromArray(piece.position, i).applyMatrix4(place); whole.position.push(q.x, q.y, q.z);
            q.fromArray(piece.normal, i).transformDirection(place); whole.normal.push(q.x, q.y, q.z);
        }
        attach(to, whole, color, (_x, _y, _z, _u, _v, load) => { carry(at.x, at.y, at.z, (b, k) => load.add(b, k)); }, plain(GEAR));
    };

    /* ---------- the belt ---------- */
    /** Where a level line on the way `a` from her middle leaves the cloth, `up` metres over the middle of the belt. */
    const rim = (a: number, over: number): Vector3 => {
        const x = Math.sin(a), z = Math.cos(a);
        let lo = 0.02, hi = 0.20;
        for (let i = 0; i < 20; i++) { const m = (lo + hi) / 2, depth = 0.026 + z * m; if (cloth(x * m, belt(depth) + over, depth) < 0) { lo = m; } else { hi = m; } }
        const depth = 0.026 + z * lo;
        return new Vector3(x * lo, belt(depth), depth);
    };
    /** The belt is stiff: it stands as far out as its upper edge must. */
    const way = (a: number): Vector3 => { const p = rim(a, 0), q = rim(a, HIGH / 2); return Math.hypot(p.x, p.z - 0.026) > Math.hypot(q.x, q.z - 0.026) ? p : q; };
    const round = shell(64, 2, (u, v) => {
        const a = u * TAU, p = way(a);
        return new Vector3(p.x + Math.sin(a) * 0.0036, p.y + (v - 0.5) * HIGH, p.z + Math.cos(a) * 0.0036);
    }, 0.0030, true);
    // On its sheet the belt lies as it is seen from the front. What is behind her is plain.
    attach(to, round, BELT, hang, (p) => { const front = p.z > 0.030; p.a = tone(GEAR); p.u = front ? BELT_SHEET + p.x : -1; p.v = front ? p.y - belt(p.z) : -1; });
    const up = new Vector3(0, 1, 0);
    for (const a of [-0.67, 0.87, 2.35, -2.35]) { put(parts.loop, way(a), up, 0.0046, GREY, 0, true); }
    put(parts.slider, way(0.52), up, 0.0046, FRAME, 0, true);
    await task.wait();

    /* ---------- the straps ---------- */
    for (const side of [1, -1]) {
        const way = PATH.map((p: number[]) => new Vector3(p[0] * side, p[1], p[2]));
        // Where they cross, her right strap lies over the left one.
        const lift = (t: number): number => 0.0024 + (side < 0 ? 0.0024 * Math.exp(-Math.pow((t - 0.143) / 0.055, 2)) : 0);
        const line = (t: number): Vector3 => lay(curve(way, t), lift(t));
        const along = (t: number): Vector3 => line(Math.min(1, t + 0.008)).sub(line(Math.max(0, t - 0.008))).normalize();
        let long = 0;
        for (let i = 0; i < 40; i++) { long += line(i / 40).distanceTo(line((i + 1) / 40)); }
        const strap = shell(4, 60, (u, v) => {
            const p = line(v), way1 = along(v), face = slope(cloth, p.x, p.y, p.z, new Vector3()), over = new Vector3().crossVectors(way1, face).normalize();
            return lay(p.addScaledVector(over, (u - 0.5) * WIDTH), lift(v));
        }, 0.0022);
        attach(to, strap, WEB, hang, (p) => { p.a = tone(GEAR); p.u = STRAP_SHEET + (p.u - 0.5) * WIDTH; p.v *= long; });
        await task.wait();
        /** The place on the strap at a height, in front. */
        const at = (y: number): number => {
            let lo = 0.36, hi = 1;
            for (let i = 0; i < 18; i++) { const m = (lo + hi) / 2; if (line(m).y > y) { lo = m; } else { hi = m; } }
            return lo;
        };
        const on = (piece: Stamp, y: number, out: number, color: Color, shift = 0): void => { const t = at(y); put(piece, line(t), along(t).multiplyScalar(-1), out, color, shift); };
        on(parts.pad, 1.3740, 0.0040, PLATE); on(parts.bar, 1.3740, 0.0048, GREY, -0.0136);
        on(parts.buckle, 1.3190, 0.0042, FRAME); on(parts.ring, 1.3190, 0.0064, GREY, 0.0048);
        on(parts.keeper, 1.2720, 0.0038, FRAME);
        await task.wait();
    }
    put(parts.plate, new Vector3(0, mix(1.284, 1.278, 0.5), -0.070), up, 0.0062, FRAME);
}
