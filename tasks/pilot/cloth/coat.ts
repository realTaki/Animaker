import { Color, Matrix4, Vector2, Vector3 } from "three";
import { task } from "clay";
import * as s from "clay/modeling";
import { CLOTH, tone } from "../drawing/toon";
import { Figure } from "../model/figure";
import { Surface, curve, grid, shell, table } from "../../../base/model/form";
import { Hang, Load, WHITE, plain, quick } from "../model/kit";
import { ARMS_DOWN, Chain, Rig } from "../pose/rig";
import { Paint, Sculpt, Stamp, Vertex, branch, clamp, mix, smoothstep, stamp } from "../../../base/model/sculpt";

/**
 * Her white coat, worn off the shoulders: it hangs from her upper arms, open in front. Everything here is measured on the drawings, so it is built as she
 * stands in them, with her arms nearly down, and `lay` takes it back to the pose the mesh is bound in.
 *
 * The body is one sheet round her from her left front edge (`u` 0) over the middle of her back (0.5) to the right one (1), slit at the back. It passes under her
 * arms. The sleeves overlap it there, and a collar folded over both tops runs round the outside of her arms from one front edge to the other.
 *
 * The drawings show the skirt wide and long; the picture of the bridge, where she is seen from behind all the time, shows it narrow, with her boots in sight. `SLIM`
 * and `HEM` say how far this one goes from the first toward the second.
 *
 * Its skirt hangs on the chains `coat0` to `coat10`, which `springs.ts` swings. The finer folds, seams and prints are drawn: `tools/coat_prints.py` paints
 * them on one sheet, by the measures below.
 */

const LINING = new Color(0xb1b8c5), LINING_LOW = new Color(0xd1dce5), BAND = new Color(0x2a2d36), CORD = new Color(0x4a64b4), NAVY = new Color(0x39415e), ZIP = new Color(0xb9bac3), DARK_ZIP = new Color(0x4b4e5b), CORNER = new Color(0x527baf);

/** Degrees her arms hang below straight out in the drawings, and how far her elbows bend. */
const HANGING = 76, ELBOWS = 8;

/* ---------- where things lie on the sheet of prints: left, top, width, height of 2048 ---------- */
const BODY = [0, 0, 2048, 1152], COLLAR = [0, 1160, 2048, 256], LEFT_SLEEVE = [0, 1424, 512, 624], RIGHT_SLEEVE = [520, 1424, 512, 624], INSIDE = [1040, 1424, 1008, 240], TAPE = [1040, 1672, 1008, 52], STITCH = [1040, 1732, 1008, 68], ARMBAND = [1040, 1808, 1008, 240];
/** Heights the pictures of the body reach from and to, and how far down the arm those of the sleeves reach. */
const LOW = 0.18, HIGH = 1.34, LONG = 0.48;
function print(p: Vertex, box: number[], u: number, v: number): void { p.u = (box[0] + clamp(u, 0.001, 0.999) * box[2]) / 2048; p.v = 1 - (box[1] + clamp(v, 0.003, 0.997) * box[3]) / 2048; }

/* ---------- the body of the coat ---------- */

// A cut through one half at a height, as drawn: height, then x and z of the front edge, of the front's bend, of the side (under her arm above 1.1), of the back's bend, and z of the back.
// On her left the front edge swerves back below her waist, behind the grip of the pistol, which reaches to z -0.067 at 0.88.
const LEFT = [
    [0.200, 0.240, -0.102, 0.274, -0.128, 0.294, -0.166, 0.235, -0.231, -0.262],
    [0.350, 0.236, -0.096, 0.271, -0.122, 0.292, -0.161, 0.233, -0.218, -0.246],
    [0.500, 0.226, -0.090, 0.253, -0.113, 0.268, -0.149, 0.215, -0.192, -0.213],
    [0.650, 0.206, -0.094, 0.229, -0.110, 0.241, -0.134, 0.193, -0.165, -0.182],
    [0.760, 0.187, -0.101, 0.206, -0.112, 0.213, -0.128, 0.172, -0.149, -0.161],
    [0.850, 0.171, -0.104, 0.186, -0.110, 0.190, -0.120, 0.155, -0.135, -0.143],
    [0.920, 0.160, -0.097, 0.173, -0.101, 0.176, -0.108, 0.142, -0.119, -0.128],
    [0.960, 0.153, -0.072, 0.167, -0.076, 0.170, -0.085, 0.137, -0.105, -0.120],
    [1.000, 0.146, -0.022, 0.159, -0.032, 0.163, -0.059, 0.136, -0.096, -0.117],
    [1.050, 0.125, 0.040, 0.142, 0.014, 0.151, -0.040, 0.135, -0.092, -0.114],
    [1.120, 0.117, 0.047, 0.138, 0.020, 0.141, -0.036, 0.139, -0.094, -0.112],
    [1.160, 0.119, 0.042, 0.135, 0.019, 0.130, -0.034, 0.140, -0.096, -0.111],
    [1.200, 0.126, 0.030, 0.132, 0.012, 0.119, -0.034, 0.140, -0.098, -0.108],
    [1.240, 0.146, 0.012, 0.139, 0.004, 0.118, -0.032, 0.139, -0.104, -0.106],
    [1.300, 0.146, 0.012, 0.139, 0.004, 0.117, -0.034, 0.138, -0.111, -0.104],
];
const RIGHT = [
    [0.200, 0.200, 0.080, 0.255, 0.020, 0.287, -0.070, 0.229, -0.201, -0.262],
    [0.350, 0.199, 0.088, 0.253, 0.027, 0.285, -0.065, 0.228, -0.188, -0.246],
    [0.500, 0.193, 0.090, 0.239, 0.032, 0.266, -0.055, 0.213, -0.162, -0.213],
    [0.650, 0.180, 0.082, 0.219, 0.029, 0.241, -0.050, 0.193, -0.140, -0.182],
    [0.800, 0.155, 0.064, 0.181, 0.021, 0.197, -0.045, 0.161, -0.118, -0.152],
    [0.950, 0.146, 0.036, 0.161, 0.004, 0.170, -0.045, 0.136, -0.097, -0.121],
    [1.050, 0.125, 0.045, 0.142, 0.016, 0.151, -0.040, 0.135, -0.092, -0.114],
    [1.120, 0.117, 0.047, 0.138, 0.020, 0.141, -0.036, 0.139, -0.094, -0.112],
    [1.160, 0.119, 0.042, 0.135, 0.019, 0.130, -0.034, 0.140, -0.096, -0.111],
    [1.200, 0.126, 0.030, 0.132, 0.012, 0.119, -0.034, 0.140, -0.098, -0.108],
    [1.240, 0.146, 0.012, 0.139, 0.004, 0.118, -0.032, 0.139, -0.104, -0.106],
    [1.300, 0.146, 0.012, 0.139, 0.004, 0.117, -0.034, 0.138, -0.111, -0.104],
];
/** Height, and the share of the drawn width and depth that the skirt has there. */
const SLIM = [[0.200, 0.870], [0.350, 0.870], [0.500, 0.885], [0.650, 0.910], [0.800, 0.955], [0.950, 1.000]];
const STEP = 0.01, ACROSS = 64;

/** One half of the sheet as a grid of points: every centimetre of height, and evenly along the cloth from the front edge (0) to the middle of the back (1). */
function halfOf(rows: number[][]): { x: Float32Array; z: Float32Array; long: Float32Array } {
    const n = Math.round((HIGH + 0.02 - LOW) / STEP) + 1, x = new Float32Array(n * (ACROSS + 1)), z = new Float32Array(n * (ACROSS + 1)), long = new Float32Array(n), FINE = 120;
    for (let j = 0; j < n; j++) {
        const slim = table(SLIM, LOW + j * STEP), c = rows[0].map((_v: number, k: number) => table(rows, LOW + j * STEP, k) * (k === 0 ? 1 : slim)), bend = new Vector3(c[7] * 0.525, 0, mix(c[8], c[9], 0.80));
        const line = [new Vector3(c[1], 0, c[2]), new Vector3(c[3], 0, c[4]), new Vector3(c[5], 0, c[6]), new Vector3(c[7], 0, c[8]), bend, new Vector3(0, 0, c[9]), new Vector3(-bend.x, 0, bend.z)];
        const p: Vector3[] = [], far: number[] = [0];
        for (let i = 0; i <= FINE; i++) { p.push(curve(line, i / FINE * 5 / 6)); if (i > 0) { far.push(far[i - 1] + p[i].distanceTo(p[i - 1])); } }
        long[j] = far[FINE];
        let k = 0;
        for (let i = 0; i <= ACROSS; i++) {
            const want = far[FINE] * i / ACROSS;
            while (k < FINE - 1 && far[k + 1] < want) { k += 1; }
            const f = clamp((want - far[k]) / Math.max(1e-9, far[k + 1] - far[k]), 0, 1), at = j * (ACROSS + 1) + i;
            x[at] = mix(p[k].x, p[k + 1].x, f); z[at] = mix(p[k].z, p[k + 1].z, f);
        }
    }
    return { x, z, long };
}
const HALVES = [halfOf(LEFT), halfOf(RIGHT)];

/** Metres of cloth from a front edge to the middle of the back. */
function reach(u: number, y: number): number { const long = HALVES[u <= 0.5 ? 0 : 1].long, h = clamp((y - LOW) / STEP, 0, 117.999), j = Math.floor(h); return mix(long[j], long[j + 1], h - j); }
/** The place round the sheet that lies `d` metres along the cloth from the middle of the back, toward her right when it is above 0. */
function beside(d: number, y: number): number { return clamp(0.5 + d / reach(d <= 0 ? 0 : 1, y) / 2, 0.004, 0.996); }

/** The sheet as it would hang without folds. */
function smooth(u: number, y: number): Vector3 {
    const half = HALVES[u <= 0.5 ? 0 : 1], t = clamp(u <= 0.5 ? u * 2 : 2 - u * 2, 0, 1) * ACROSS, h = clamp((y - LOW) / STEP, 0, 117.999), i = Math.min(ACROSS - 1, Math.floor(t)), j = Math.floor(h), a = t - i, b = h - j, k = j * (ACROSS + 1) + i, w = ACROSS + 1;
    const of = (m: Float32Array): number => mix(mix(m[k], m[k + 1], a), mix(m[k + w], m[k + w + 1], a), b);
    return new Vector3(of(half.x) * (u <= 0.5 ? 1 : -1), y, of(half.z));
}
/** Which way is out of the sheet, level with the floor. */
function outward(u: number, y: number): Vector3 {
    const a = smooth(Math.max(0, u - 0.012), y), b = smooth(Math.min(1, u + 0.012), y);
    return new Vector3(a.z - b.z, 0, b.x - a.x).normalize();
}

// Long folds of the skirt: where round the sheet, how wide, and how far they stand out at the hem.
const FOLDS = [[0.045, 0.030, -0.006], [0.115, 0.034, 0.006], [0.205, 0.030, -0.010], [0.290, 0.034, 0.006], [0.352, 0.026, -0.008], [0.415, 0.030, 0.006], [0.585, 0.030, 0.006], [0.652, 0.026, -0.008], [0.712, 0.030, 0.006], [0.800, 0.034, -0.008], [0.900, 0.040, 0.006]];
function bump(x: number, middle: number, wide: number): number { const d = (x - middle) / wide; return Math.exp(-d * d); }
function fold(u: number, y: number): number {
    let sum = 0;
    for (const f of FOLDS) { sum += f[2] * bump(u, f[0], f[1]); }
    return sum * smoothstep(0.82, 0.28, y);
}
/** A place on the coat's body, `lift` metres outside it. */
function bodyAt(u: number, y: number, lift = 0): Vector3 { return smooth(u, y).addScaledVector(outward(u, y), fold(u, y) + lift); }

/** Heights of the hem and of the upper edge, from a front edge (0) to the middle of the back (1). */
const HEM = quick([[0, 0.254], [0.10, 0.280], [0.22, 0.314], [0.36, 0.346], [0.52, 0.366], [0.70, 0.374], [0.86, 0.374], [1, 0.374]], 1), TOP = quick([[0, 1.236], [0.10, 1.226], [0.20, 1.194], [0.36, 1.190], [0.46, 1.312], [0.56, 1.316], [0.75, 1.298], [1, 1.286]], 1);
/** The hem at a place round the sheet. On her left the point of the front corner is the end of the zip. */
function hemAt(u: number): number { return HEM(inner(u)) + (u <= 0.5 ? 0.014 * smoothstep(0.08, 0, u) : 0); }
const inner = (u: number): number => u <= 0.5 ? u * 2 : 2 - u * 2;

/* ---------- its bones ---------- */

const COUNT = 11, DROP = [0.970, 0.775, 0.570, 0.350];
/** Below this height the back is slit. */
const SLIT = 0.590;

/** Bones for the skirt of the coat, in the bound pose. */
export function coatChains(): Chain[] {
    const out: Chain[] = [];
    for (let i = 0; i < COUNT; i++) { out.push({ name: "coat" + String(i), parent: "pelvis", points: DROP.map((y: number) => bodyAt(i / (COUNT - 1), y)) }); }
    return out;
}

/** How much of the top of the coat her upper arms carry, by how far out to the side it lies. The rest stays with her back, so it keeps its place when she lifts an arm. */
function armful(x: number): number { return smoothstep(0.100, 0.180, Math.abs(x)); }

/** The way round her arm in degrees, and metres down along it. */
type Around = { a: number; s: number };
type Bones = { body: Hang; /** How much of a place on the body, or on a sleeve, goes with the arm on its side. */ lifted: (x: number, y: number, u: number) => number; carried: (side: number, a: number, d: number) => number; chest: number; upper: number[]; /** The same for a place `x` out from her middle and `y` up, `u` round the sheet. */ hung: (x: number, y: number, u: number, load: Load) => void; /** `at` says where round and down the arm a place of the part lies. Without it that is measured. */ sleeve: (side: number, at?: (u: number, v: number) => Around) => Hang; /** What the arms' turn from the bound pose to that of the drawings does to a point. */ turns: Map<number, Matrix4> };

/** Her arm as it hangs in the drawings. `s` is metres from the shoulder joint down along it, `a` the way round it in degrees: 0 in front, 90 outside, 180 behind, -90 beside her body. */
class Arm {
    readonly side: number;
    private readonly from: Vector3; private readonly elbow: Vector3; private readonly end: Vector3;
    readonly upper: number;
    constructor(fig: Figure, side: number, turns: Matrix4[]) {
        const flat = new Vector3(side, 1, 1);
        this.side = side;
        this.from = fig.shoulder.clone().multiply(flat);
        this.elbow = fig.elbow.clone().multiply(flat).applyMatrix4(turns[0]);
        this.end = fig.wrist.clone().multiply(flat).applyMatrix4(turns[1]);
        this.upper = this.from.distanceTo(this.elbow);
    }
    middle(d: number): Vector3 {
        const up = this.elbow.clone().sub(this.from).normalize(), low = this.end.clone().sub(this.elbow).normalize(), k = d - this.upper;
        // The cloth rounds the corner at her elbow.
        const past = k < -0.05 ? 0 : k > 0.05 ? k : (k + 0.05) * (k + 0.05) / 0.2;
        return this.from.clone().addScaledVector(up, d - past).addScaledVector(low, past);
    }
    /** Three directions at `d`: down the arm, out from her side, forward. */
    frame(d: number): Vector3[] {
        const down = this.middle(d + 0.01).sub(this.middle(d - 0.01)).normalize(), out = new Vector3(this.side, 0, 0);
        out.addScaledVector(down, -out.dot(down)).normalize();
        return [down, out, new Vector3().crossVectors(out, down).multiplyScalar(-this.side).normalize()];
    }
    /** Where a point lies along and round the arm. */
    find(x: number, y: number, z: number): Around {
        const p = new Vector3(x, y, z);
        let d = 0.2;
        for (let i = 0; i < 6; i++) { d = clamp(d + p.clone().sub(this.middle(d)).dot(this.frame(d)[0]), -0.05, 0.56); }
        const f = this.frame(d), q = p.sub(this.middle(d));
        return { s: d, a: Math.atan2(q.dot(f[1]), q.dot(f[2])) * 180 / Math.PI };
    }
}

// Metres down the arm, then how far the sleeve stands from its middle: outside, beside her body, in front, behind.
const SLEEVE = [
    [0.020, 0.0470, 0.0400, 0.0420, 0.0660], [0.060, 0.0450, 0.0385, 0.0410, 0.0670], [0.110, 0.0415, 0.0365, 0.0380, 0.0680], [0.160, 0.0405, 0.0360, 0.0350, 0.0710], [0.200, 0.0400, 0.0400, 0.0345, 0.0740],
    [0.240, 0.0405, 0.0455, 0.0355, 0.0760], [0.290, 0.0405, 0.0500, 0.0350, 0.0750], [0.350, 0.0400, 0.0505, 0.0345, 0.0735], [0.420, 0.0390, 0.0460, 0.0350, 0.0705], [0.480, 0.0390, 0.0395, 0.0360, 0.0690],
];
const WIDTH = [quick(SLEEVE, 1), quick(SLEEVE, 2), quick(SLEEVE, 3), quick(SLEEVE, 4)];
/** How far up the arm the sleeve reaches, round it. */
const CAP = [[-180, 0.030], [-150, 0.060], [-120, 0.115], [-90, 0.145], [-60, 0.135], [-30, 0.112], [0, 0.098], [45, 0.080], [90, 0.066], [135, 0.040], [180, 0.030]];

// Folds of a sleeve: where down the arm and round it, how long each way (metres, degrees), how much it leans (metres per degree) and how far it stands out.
const CREASES = [[0.215, 20, 0.009, 62, 0.00022, 0.0050], [0.246, 0, 0.010, 66, -0.00012, -0.0060], [0.272, 30, 0.010, 66, 0.00020, 0.0045], [0.300, -20, 0.010, 52, -0.00022, -0.0035], [0.185, 150, 0.014, 50, -0.00025, 0.0040], [0.330, 150, 0.018, 54, 0.00030, 0.0035], [0.375, 40, 0.014, 60, 0.00028, 0.0030], [0.395, -110, 0.014, 60, -0.0002, 0.0030]];
function crease(d: number, a: number): number {
    let sum = 0;
    for (const c of CREASES) { const b = ((a - c[1] + 540) % 360) - 180, q = (d - c[0] - b * c[4]) / c[2], r = b / c[3]; sum += c[5] * Math.exp(-q * q - r * r); }
    return sum;
}
/** A place on a sleeve, `lift` metres outside it. */
function sleeveAt(arm: Arm, a: number, d: number, lift = 0): Vector3 {
    const r = a * Math.PI / 180, o = Math.sin(r), c = Math.cos(r), f = arm.frame(d), g = crease(d, a) + lift;
    return arm.middle(d).addScaledVector(f[1], o * (WIDTH[o > 0 ? 0 : 1](d) + g)).addScaledVector(f[2], c * (WIDTH[c > 0 ? 2 : 3](d) + g));
}

function bonesOf(rig: Rig, arms: Arm[], turns: Map<number, Matrix4>): Bones {
    const id = (n: string): number => { const k = rig.id.get(n); if (k === undefined) { throw new Error("no joint " + n); } return k; };
    const spine = ["pelvis", "spine_01", "spine_02", "spine_03"].map((n: string) => id(n)), levels = [0.980, 1.060, 1.140], chains: number[][] = [];
    for (let i = 0; i < COUNT; i++) { chains.push([0, 1, 2].map((k: number) => id(`coat${i}_${k}`))); }
    const upper = [id("upperarm_l"), id("upperarm_r")], lower = [id("lowerarm_l"), id("lowerarm_r")], chest = spine[3];
    // None of these shares may change quickly from one place to the next, or the cloth between them folds inside out when the arm is far from where it hangs.
    const lifted = (x: number, y: number, u: number): number => Math.max(armful(x) * smoothstep(1.10, 1.24, y), 0.27 * bump(inner(u), 0.28, inner(u) > 0.28 ? 0.21 : 0.16) * smoothstep(1.00, 1.20, y) * smoothstep(1.30, 1.24, y));
    const hung = (x: number, y: number, u: number, load: Load): void => {
        const skirt = smoothstep(1.030, 0.930, y), second = smoothstep(DROP[1] + 0.07, DROP[1] - 0.07, y), third = smoothstep(DROP[2] + 0.07, DROP[2] - 0.07, y);
        // Beside the slit each flap leans on the chain on its own side, so a stride opens it.
        const part = smoothstep(SLIT, SLIT - 0.20, y) * 0.30, near = u <= 0.5 ? -part * smoothstep(0.38, 0.5, u) : part * smoothstep(0.62, 0.5, u);
        const c = clamp(u * (COUNT - 1) + near, 0, COUNT - 1), i = Math.min(COUNT - 2, Math.floor(c)), f = c - i;
        for (const [k, share] of [[i, 1 - f], [i + 1, f]]) {
            load.add(chains[k][0], share * skirt * (1 - second)); load.add(chains[k][1], share * skirt * second * (1 - third)); load.add(chains[k][2], share * skirt * third);
        }
        const arm = lifted(x, y, u);
        load.add(upper[x > 0 ? 0 : 1], (1 - skirt) * arm);
        for (let k = 0; k < 4; k++) {
            const from = k === 0 ? 1 : smoothstep(levels[k - 1] - 0.060, levels[k - 1] + 0.060, y), to = k === 3 ? 1 : 1 - smoothstep(levels[k] - 0.060, levels[k] + 0.060, y);
            load.add(spine[k], Math.min(from, to) * (1 - skirt) * (1 - arm));
        }
    };
    // Both sides of a sheet get the bones of the same place on it. If each took its own, the inside would push through the outside where she lifts an arm.
    const body: Hang = (_x, y, _z, u, _v, load) => { hung(smooth(u, y).x, y, u, load); };
    // The upper edge of a sleeve goes with the arm in front, where the arm would push through it, and mostly so under the arm, where it would turn inside out; behind it stays with her back.
    const carried = (side: number, a: number, d: number): number => {
        const top = table(CAP, a), ahead = 0.95 * smoothstep(-70, -10, a) * smoothstep(150, 90, a), round = a > 90 ? a - 360 : a, under = 0.95 * (round < -95 ? bump(round, -95, 78) : smoothstep(60, 0, round));
        return Math.max(armful(sleeveAt(arms[side], a, d).x), mix(Math.max(ahead, under), 1, smoothstep(top + 0.005, top + 0.075, d)));
    };
    const sleeve = (side: number, at?: (u: number, v: number) => Around): Hang => {
        const arm = arms[side];
        return (x, y, z, u, v, load) => {
            const { s: d, a } = at === undefined ? arm.find(x, y, z) : at(u, v), front = 0.5 + 0.5 * Math.cos(a * Math.PI / 180);
            // The cloth is stretched over the point of her elbow and gathers in a longer stretch inside the bend.
            const bent = smoothstep(arm.upper - mix(0.030, 0.042, front), arm.upper + mix(0.030, 0.042, front), d), k = carried(side, a, d);
            load.add(chest, 1 - k); load.add(upper[side], k * (1 - bent)); load.add(lower[side], k * bent);
        };
    };
    return { body, lifted, carried, chest, upper, hung, sleeve, turns };
}

/** Puts a shape made as she stands in the drawings on the skeleton, in the pose that is bound. */
function lay(to: Sculpt, bones: Bones, shape: Stamp, color: Color, hang: Hang, paint: Paint): void {
    const joints: number[] = [], weights: number[] = [], load = new Load(), n = shape.position.length / 3, still = new Matrix4(), m = new Matrix4(), p = new Vector3();
    for (let i = 0; i < n; i++) {
        const k = i * 3, e = new Array<number>(16).fill(0);
        load.clear();
        p.set(shape.position[k], shape.position[k + 1], shape.position[k + 2]);
        hang(p.x, p.y, p.z, shape.uv[i * 2], shape.uv[i * 2 + 1], load);
        load.write(joints, weights);
        for (let b = 0; b < 4; b++) { const t = (bones.turns.get(joints[i * 4 + b]) ?? still).elements, w = weights[i * 4 + b]; for (let c = 0; c < 16; c++) { e[c] += t[c] * w; } }
        const x = shape.normal[k], y = shape.normal[k + 1], z = shape.normal[k + 2];
        p.applyMatrix4(m.fromArray(e).invert());
        shape.position[k] = p.x; shape.position[k + 1] = p.y; shape.position[k + 2] = p.z;
        p.set(e[0] * x + e[1] * y + e[2] * z, e[4] * x + e[5] * y + e[6] * z, e[8] * x + e[9] * y + e[10] * z).normalize();
        shape.normal[k] = p.x; shape.normal[k + 1] = p.y; shape.normal[k + 2] = p.z;
    }
    to.skinned(shape, joints, weights, color, paint);
}

/**
 * Cloth with two sides and a thin closed edge, as `shell` makes it. Its first and last rows are narrow, `eu` and `ev` of its width and length, and the points on
 * the edge itself lean outward: that rounds the edge a little and lets the outline show along it from either side. `sewn` names the end of `u` (0 or 1) where
 * it runs on into another sheet.
 */
function cloth(nu: number, nv: number, at: Surface, thick: number, eu: number, ev: number, closed = false, sewn = -1): Stamp {
    const even = (t: number, n: number, e: number): number => { const i = Math.round(t * n); return i === 0 ? 0 : i === n ? 1 : mix(e, 1 - e, (i - 1) / (n - 2)); }, w = nu + 1, n = w * (nv + 1);
    const out = shell(nu, nv, (u, v) => at(closed ? u : even(u, nu, eu), even(v, nv, ev)), thick, closed), p = new Vector3(), q = new Vector3();
    for (let i = 0; i < out.uv.length; i += 2) { if (!closed) { out.uv[i] = even(out.uv[i], nu, eu); } out.uv[i + 1] = even(out.uv[i + 1], nv, ev); }
    for (const base of [0, n]) {
        for (let j = 0; j <= nv; j++) {
            for (let i = 0; i <= nu; i++) {
                const k = (base + j * w + i) * 3, lean = (inward: number): void => { p.fromArray(out.position, k).sub(q.fromArray(out.position, k + inward * 3)).normalize(); out.normal[k] += p.x * 0.9; out.normal[k + 1] += p.y * 0.9; out.normal[k + 2] += p.z * 0.9; };
                if (j === 0) { lean(w); } else if (j === nv) { lean(-w); }
                if (!closed && i === 0 && sewn !== 0) { lean(1); } else if (!closed && i === nu && sewn !== 1) { lean(-1); }
                p.fromArray(out.normal, k).normalize();
                out.normal[k] = p.x; out.normal[k + 1] = p.y; out.normal[k + 2] = p.z;
            }
        }
    }
    return out;
}

/** Paints a sheet of `nu` by `nv` squares: its front, then its back, then its edges. */
function sides(nu: number, nv: number, front: Paint, back: Paint, edge: Paint): Paint {
    const n = (nu + 1) * (nv + 1);
    let k = 0;
    return (p) => { const at = k; k += 1; if (at < n) { front(p); } else if (at < n * 2) { back(p); } else { edge(p); } };
}
const white: Paint = plain(CLOTH);
function dyed(p: Vertex, c: Color): void { p.r = c.r; p.g = c.g; p.b = c.b; }
/** Lining is painted dark and stays in the shade: `paint/coat.ts` knows it by where it lies on the sheet, or by this `v`. */
const SHADE = tone(CLOTH, 0.12);
const lining: Paint = (p) => { p.u = -1; p.v = -3; p.a = SHADE; dyed(p, LINING); };

/** A hard part laid on the cloth: its underside at `at`, facing `out`. */
function placed(part: s.Part, at: Vector3, out: Vector3, along: Vector3): Stamp {
    const made = stamp(part), x = along.clone().addScaledVector(out, -along.dot(out)).normalize(), z = new Vector3().crossVectors(x, out), m = new Matrix4().makeBasis(x, out, z).setPosition(at.x, at.y, at.z), q = new Vector3();
    for (let i = 0; i < made.position.length; i += 3) {
        q.set(made.position[i], made.position[i + 1], made.position[i + 2]).applyMatrix4(m); made.position[i] = q.x; made.position[i + 1] = q.y; made.position[i + 2] = q.z;
        q.set(made.normal[i], made.normal[i + 1], made.normal[i + 2]).transformDirection(m); made.normal[i] = q.x; made.normal[i + 1] = q.y; made.normal[i + 2] = q.z;
    }
    return made;
}

/* ---------- the parts ---------- */

async function skirtAndBack(to: Sculpt, bones: Bones): Promise<void> {
    const NU = 50, NV = 46;
    const lined: Paint = (p) => { const u = p.u, k = smoothstep(1.0, 0.33, p.y); dyed(p, LINING); p.r = mix(p.r, LINING_LOW.r, k); p.g = mix(p.g, LINING_LOW.g, k); p.b = mix(p.b, LINING_LOW.b, k); print(p, INSIDE, u, (HIGH - p.y) / (HIGH - LOW)); p.a = SHADE; };
    for (const half of [0, 1]) {
        const way = (u: number): number => (u + half) / 2;
        const at: Surface = (u, v) => { const w = way(u); return bodyAt(w, mix(hemAt(w), TOP(inner(w)), v)); };
        const flap = cloth(NU, NV, at, 0.0036, 0.006, 0.0026, false, 1 - half);
        for (let i = 0; i < flap.uv.length; i += 2) { flap.uv[i] = way(flap.uv[i]); }
        lay(to, bones, flap, WHITE, (x, y, z, u, v, load) => bones.body(x, y, z, half === 0 ? u : Math.max(0.50001, u), v, load), sides(NU, NV, (p) => { print(p, BODY, p.u, (HIGH - p.y) / (HIGH - LOW)); p.a = tone(CLOTH, 0.5); }, lined, white));
        await task.wait();
    }
    // Behind the slit lies a strip of cloth that belongs to the right flap.
    const tuck = (u: number, v: number): number => 0.5 + (u - 0.5) * 0.074 * (1 - 0.96 * v), low = Math.min(HEM(1) + 0.022, SLIT - 0.001), under = cloth(8, 20, (u, v) => bodyAt(tuck(u, v), mix(low, SLIT, v), -0.0085), 0.003, 0.09, 0.008);
    // A coat that ends above the slit has none.
    if (low === HEM(1) + 0.022) { lay(to, bones, under, WHITE, (x, y, z, u, v, load) => bones.body(x, y, z, Math.max(0.50001, tuck(u, v)), v, load), sides(8, 20, plain(CLOTH, 0.38), (p) => { lined(p); p.u = -1; p.v = -3; }, lining)); }

    /* the half belt and its loops */
    // Laid out in metres from the middle of the back, as the cloth on her left ends sooner.
    const LEFT_END = -0.166, RIGHT_END = 0.184, middle = (d: number): number => mix(1.011, 0.976, Math.pow(Math.abs(d) / 0.181, 1.7)), girdle = (d: number, over: number, lift: number): Vector3 => { const y = middle(d) + over; return bodyAt(beside(d, y), y, lift); };
    const belt = cloth(62, 6, (u, v) => girdle(mix(LEFT_END, RIGHT_END, u), mix(-0.0215, 0.0215, v), 0.0060), 0.0036, 0.004, 0.050);
    for (let i = 0; i < belt.uv.length; i += 2) { belt.uv[i] = beside(mix(LEFT_END, RIGHT_END, belt.uv[i]), 0.99); }
    lay(to, bones, belt, WHITE, bones.body, sides(62, 6, (p) => { print(p, STITCH, p.u, 1 - p.v); p.a = tone(CLOTH, 0.5); }, white, white));
    for (const d of [-0.092, 0.092]) {
        const loop = cloth(6, 14, (u, v) => girdle(d + mix(-0.0082, 0.0082, u), mix(-0.028, 0.028, v), mix(0.0042, 0.0125, smoothstep(0, 0.14, v) * smoothstep(1, 0.86, v))), 0.0030, 0.10, 0.030);
        lay(to, bones, loop, WHITE, (px, y, z, _u, v, load) => bones.body(px, y, z, beside(d, 0.99), v, load), white);
    }

    /* the strip down the inner side of her left front edge: white tape, a grey zip on it, and a blue corner at the hem */
    const across = (y: number): number => mix(0.024, 0.0040, smoothstep(0.80, 1.09, y)), strip = (u: number, y: number, lift: number): Vector3 => bodyAt(0, y, lift - 0.0015).add(new Vector3(-0.965, 0, -0.262).multiplyScalar(across(y) * (1 - u) - 0.0015));
    // Each piece: from and to across the strip, height of its lower end at either side, of its upper end at either side, how far it lies on top, squares along it.
    // The lower ends were measured with the front corner of the hem at 0.254 and go up and down with it.
    const h = HEM(0) - 0.254, pieces = [[0, 1, 0.237 + h, 0.268 + h, 1.095, 1.095, 0, 44], [0.20, 0.90, 0.296 + h, 0.269 + h, 1.075, 1.075, 0.0016, 40], [0.20, 0.90, 0.2445 + h, 0.2665 + h, 0.2955 + h, 0.2685 + h, 0.0016, 4]], dyes = [WHITE, ZIP, CORNER];
    for (let k = 0; k < 3; k++) {
        const c = pieces[k], tape = cloth(4, c[7], (u, v) => strip(mix(c[0], c[1], u), mix(mix(c[2], c[3], u), mix(c[4], c[5], u), v), c[6]), 0.0014, 0.10, k === 2 ? 0.06 : 0.003);
        lay(to, bones, tape, dyes[k], (x, y, z, _u, v, load) => bones.body(x, y, z, 0, v, load), sides(4, c[7], (p) => { if (k === 1) { print(p, TAPE, p.v, p.u); } p.a = tone(CLOTH, 0.62); }, lining, white));
    }
    await task.wait();
}

// Where the collar folds over, and its outer edge, from her left front edge round the outside of her arm to the middle of her back.
const FOLD = [[0.1250, 1.046, 0.045], [0.1170, 1.112, 0.047], [0.1165, 1.150, 0.044], [0.124, 1.190, 0.033], [0.135, 1.220, 0.020], [0.151, 1.248, 0.007], [0.171, 1.275, -0.010], [0.189, 1.298, -0.038], [0.194, 1.317, -0.066], [0.186, 1.331, -0.091], [0.163, 1.333, -0.107], [0.138, 1.326, -0.113], [0.100, 1.313, -0.112], [0.050, 1.301, -0.107], [0, 1.296, -0.105]].map((p: number[]) => new Vector3(p[0], p[1], p[2]));
const EDGE = [[0.1260, 1.060, 0.043], [0.1235, 1.102, 0.047], [0.1330, 1.137, 0.049], [0.154, 1.173, 0.040], [0.178, 1.196, 0.029], [0.205, 1.217, 0.014], [0.233, 1.236, -0.012], [0.254, 1.250, -0.045], [0.260, 1.258, -0.082], [0.243, 1.262, -0.116], [0.205, 1.262, -0.136], [0.160, 1.252, -0.143], [0.110, 1.240, -0.138], [0.053, 1.229, -0.130], [0, 1.225, -0.127]].map((p: number[]) => new Vector3(p[0], p[1], p[2]));

/** Where the tab on it lies: along it from and to, across it from and to. */
const TAB_AT = [0.255, 0.292, 0.045, 0.155];

/** A place on the collar: `u` runs from her left front edge to the right one, `v` from its outer edge (0) over the fold (0.6) to its foot inside (1). */
function collarAt(u: number, v: number, lift = 0): Vector3 {
    const t = inner(u), f = curve(FOLD, t), side = Math.min(f.y, 1.236), e = bodyAt(0.013, side, 0.0045).lerp(curve(EDGE, t), smoothstep(0.02, 0.16, t)), along = curve(FOLD, Math.min(1, t + 0.01)).sub(curve(FOLD, Math.max(0, t - 0.01))), out = new Vector3(e.x - f.x, 0, e.z - f.z), level = new Vector3(along.x, 0, along.z).normalize();
    out.addScaledVector(level, -out.dot(level)).normalize();
    const face = new Vector3().subVectors(e, f).cross(along).normalize();
    if (face.dot(out) < 0) { face.negate(); }
    const wide = smoothstep(0, 0.22, t), back = smoothstep(0.20, 0.36, t);
    // Behind her it stands over the upper edge of the back. In front it is folded round the front edge instead, and runs out to a point there.
    const wrap = (u0: number, away: number, behind: Vector3): Vector3 => bodyAt(u0, side, away).lerp(behind, back), round = new Vector3().subVectors(bodyAt(0, side), bodyAt(0.02, side)).normalize().multiplyScalar(0.0022 * (1 - back));
    const line = [e, f.clone().lerp(e, 0.66).addScaledVector(face, 0.0070 * wide), f.clone().lerp(e, 0.30).addScaledVector(face, 0.0085 * wide),
        wrap(0, 0.0045, f.clone().addScaledVector(out, 0.0045).add(new Vector3(0, 0.0015, 0))).add(round), wrap(0, -0.0070, f.clone().addScaledVector(out, -0.0055).add(new Vector3(0, 0.0010, 0))).add(round), wrap(0.025, -0.0085, f.clone().addScaledVector(out, -0.0078).add(new Vector3(0, -0.022, 0)))];
    const end = bodyAt(0.007, side, -0.0018), open = Math.sqrt(clamp(t / 0.03, 0, 1));
    for (const q of line) { q.lerp(end, 1 - open); }
    const p = curve(line, v);
    if (lift !== 0) { p.addScaledVector(face, lift); }
    if (u > 0.5) { p.x = -p.x; }
    return p;
}

function collar(to: Sculpt, bones: Bones): void {
    // It goes with the cloth it is sewn to: all of its width with the place where it folds.
    const NU = 88, NV = 14, hang: Hang = (_x, _y, _z, u, _v, load) => { const f = curve(FOLD, inner(u)); bones.hung(u <= 0.5 ? f.x : -f.x, f.y, u <= 0.5 ? 0 : 1, load); }, drawn: Paint = (p) => { print(p, COLLAR, p.u, 1 - p.v); p.a = tone(CLOTH, 0.5); };
    lay(to, bones, cloth(NU, NV, (u, v) => collarAt(u, v), 0.0036, 0.004, 0.030), WHITE, hang, sides(NU, NV, drawn, plain(CLOTH, 0.5), white));
    // A small tab on her left side.
    const [from, till, low, high] = TAB_AT, tab = cloth(10, 5, (u, v) => collarAt(mix(from, till, u), mix(low, high, v), 0.0040), 0.0022, 0.05, 0.12);
    for (let i = 0; i < tab.uv.length; i += 2) { tab.uv[i] = mix(from, till, tab.uv[i]); tab.uv[i + 1] = mix(low, high, tab.uv[i + 1]); }
    lay(to, bones, tab, WHITE, hang, sides(10, 5, drawn, white, white));
}

/** Metres down her arm at which a place on the armband lies, `v` from its lower to its upper edge. It is cut away under her arm, where it would be pulled when she lifts it. */
function bandDown(a: number, v: number): number {
    const r = a * Math.PI / 180;
    return mix(0.226, 0.136 + 0.050 * bump(a, -88, 34), v) - 0.004 * Math.sin(r) + 0.004 * Math.cos(r) * (1 - v);
}
/** A place on the armband: it hangs looser on the outside and flares. */
function bandAt(arm: Arm, a: number, v: number, lift = 0): Vector3 {
    const o = Math.sin(a * Math.PI / 180), d = bandDown(a, v), loose = mix(0.0085, 0.0045, v) + mix(0.0145, 0.0110, v) * Math.pow(Math.max(0, o), 1.5);
    const r = a * Math.PI / 180, f = arm.frame(d), c = Math.cos(r), g = loose + lift + 0.0015 * Math.sin(a * 0.09 + 1);
    return arm.middle(d).addScaledVector(f[1], o * (WIDTH[o > 0 ? 0 : 1](d) + g)).addScaledVector(f[2], c * (WIDTH[c > 0 ? 2 : 3](d) + g));
}

// The turned-up cuff cut lengthwise, from its foot inside the sleeve round the lower edge to its upper edge: metres down the arm, metres outside the sleeve.
const CUFF = [[0.436, -0.0050], [0.462, -0.0050], [0.4735, -0.0042], [0.4775, -0.0010], [0.4775, 0.0032], [0.4745, 0.0058], [0.462, 0.0068], [0.440, 0.0070], [0.421, 0.0072], [0.4155, 0.0066], [0.4142, 0.0042], [0.4170, 0.0012]].map((c: number[]) => new Vector3(c[0], c[1], 0));

async function sleeve(to: Sculpt, bones: Bones, arm: Arm, index: number): Promise<void> {
    const side = arm.side, NU = 44, NV = 42, box = index === 0 ? LEFT_SLEEVE : RIGHT_SLEEVE, turn = (u: number): number => side * (u * 360 - 180);
    const down = (u: number, v: number): Around => { const a = turn(u); return { a, s: mix(0.470, table(CAP, a), v) }; }, rolled = (u: number, v: number): Around => ({ a: turn(u), s: curve(CUFF, v).x });
    lay(to, bones, cloth(NU, NV, (u, v) => { const q = down(u, v); return sleeveAt(arm, q.a, q.s); }, 0.0032, 0, 0.008, true), WHITE, bones.sleeve(index, down), sides(NU, NV, (p) => {
        const q = down(p.u, p.v); print(p, box, q.a / 360 + 0.5, q.s / LONG); p.a = tone(CLOTH, 0.5);
    }, lining, white));
    // Under her arm a piece of cloth joins the sleeve to the body. It lies hidden in the fold there until she lifts the arm: its lower third runs inside the body's cloth, its upper third inside the sleeve.
    const seam = (u: number): number[] => { const t = index === 0 ? u : 1 - u; return [mix(0.09, 0.47, t), mix(-12, -170, t)]; }, round = (t: number): number => side === 1 ? t / 2 : 1 - t / 2, INSET = -0.0042;
    const onBody = (t: number, v: number): number => TOP(t) - mix(0.012, 0.002, clamp(v * 3, 0, 1)), onSleeve = (a: number, v: number): number => table(CAP, a) + mix(0.002, 0.040, clamp(v * 3 - 2, 0, 1)), across = (v: number): number => clamp(v * 3 - 1, 0, 1);
    const gusset = cloth(26, 9, (u, v) => { const [t, a] = seam(u); return bodyAt(round(t), onBody(t, v), INSET).lerp(sleeveAt(arm, a, onSleeve(a, v), INSET), across(v)); }, 0.0006, 0.01, 0.02);
    // It lies folded and opens either way, so its outline could end up in front of it as a black patch. With all its normals toward the joint of her shoulder that stays behind it, however the arm moves. It is in the shade there anyway.
    const joint = arm.middle(0), n = new Vector3();
    for (let i = 0; i < gusset.normal.length; i += 3) { n.fromArray(gusset.position, i).sub(joint).normalize(); gusset.normal[i] = -n.x; gusset.normal[i + 1] = -n.y; gusset.normal[i + 2] = -n.z; }
    lay(to, bones, gusset, WHITE, (_x, _y, _z, u, v, load) => {
        const [t, a] = seam(u), y = onBody(t, v), at = smooth(round(t), y).x, k = mix(bones.lifted(at, y, round(t)), bones.carried(index, a, onSleeve(a, v)), across(v));
        if (across(v) === 0) { bones.hung(at, y, round(t), load); } else { load.add(bones.chest, 1 - k); load.add(bones.upper[index], k); }
    }, plain(CLOTH, 0.5));
    await task.wait();
    lay(to, bones, grid(NU, 22, (u, v) => { const c = curve(CUFF, v); return sleeveAt(arm, turn(u), c.x, c.y - crease(c.x, turn(u))); }, true), WHITE, bones.sleeve(index, rolled), (p) => {
        const v = p.v; if (v < 0.27) { lining(p); } else { print(p, STITCH, p.u, Math.min(0.5, 0.14 + (curve(CUFF, v).x - 0.4225) / 0.043)); p.a = tone(CLOTH, 0.5); }
    });

    /* cuff tabs: a strap round the outside, pointed at a buttoned end */
    const from = index === 0 ? 52 : 92, till = 160, half = 0.0165, TAB = 0.4455, girth = (WIDTH[0](TAB) + WIDTH[3](TAB)) / 2 + 0.010, point = 0.013 / (girth * (till - from) * Math.PI / 180), grown = (d: number, a: number, lift: number): Vector3 => sleeveAt(arm, a, d, 0.0072 + lift - crease(d, a));
    const pointed = (t: number): number => mix(0.42, 1, clamp(t / point, 0, 1)), hang = bones.sleeve(index);
    const strap = cloth(30, 6, (u, v) => { const t = side === 1 ? u : 1 - u, h = Math.min(index === 0 ? pointed(t) : 1, pointed(1 - t)); return grown(TAB + mix(half, -half, v) * h, mix(from, till, t), 0.0046); }, 0.0024, 0.012, 0.050);
    lay(to, bones, strap, WHITE, hang, sides(30, 6, (p) => { print(p, STITCH, p.u, 1 - p.v); p.a = tone(CLOTH, 0.5); }, white, white));
    const button = (a: number): void => {
        const at = grown(TAB, a, 0.0058), out = grown(TAB, a, 0.0158).sub(at), disc = s.shade(s.revolve(`button${index}_${a}`, [[0, 0], [0.0062, 0], [0.0062, 0.0020], [0.0056, 0.0030], [0.0046, 0.0030], [0.0038, 0.0018], [0, 0.0018]].map((q: number[]) => new Vector2(q[0], q[1]))), 100);
        lay(to, bones, placed(disc, at, out.normalize(), arm.frame(TAB)[0]), WHITE, hang, white);
    };
    button(till - 13);
    if (index === 0) { button(from + 14); }
    await task.wait();
}

/** Her left sleeve carries a black band with the ship's mark, and two blue lacings below it. */
async function markings(to: Sculpt, bones: Bones, arm: Arm): Promise<void> {
    const NU = 48, hang = bones.sleeve(0), turn = (u: number): number => u * 360 - 180;
    lay(to, bones, cloth(NU, 7, (u, v) => bandAt(arm, turn(u), v), 0.0030, 0, 0.025, true), BAND, bones.sleeve(0, (u, v) => ({ a: turn(u), s: bandDown(turn(u), v) })), sides(NU, 7, (p) => { print(p, ARMBAND, p.u, 1 - p.v); p.a = tone(CLOTH, 0.5); }, plain(CLOTH, 0.12), plain(CLOTH)));
    s.detail(10, () => {
        const on = (a: number, d: number, lift: number): Vector3 => sleeveAt(arm, a, d, lift), wide = 21, mid = 128;
        for (const [k, top, low, over] of [[0, 0.244, 0.270, 0.006], [1, 0.296, 0.324, 0.018]]) {
            for (const way of [-1, 1]) {
                const a = mid + way * wide, at = on(a, top, 0.0010), ring = s.torus(`eyelet${k}_${way}`, 0.0092, 0.0024);
                lay(to, bones, placed(ring, at, on(a, top, 0.01).sub(at).normalize(), arm.frame(top)[0]), NAVY, hang, plain(CLOTH));
                // Each cord dips into its eyelet, crosses the other and runs on a little.
                const past = over / (low - top), height = way === 1 ? 0.0078 : 0.0044, line = [on(a, top, -0.0020), on(a - way * 2.0, top + 0.002, 0.0048), on(mid + way * wide * 0.45, mix(top, low, 0.55), mix(0.0046, height, 0.6)), on(mid, low, height), on(mid - way * wide * past, low + over, 0.0044)];
                lay(to, bones, stamp(branch(`cord${k}_${way}_`, line, 0.0074, 1)), CORD, hang, plain(CLOTH));
            }
        }
        // The lower lacing ends at a bar.
        const at = on(mid, 0.3465, 0.0016), bar = s.shade(s.fillet(s.box("bar", 0.0380, 0.0110, 0.0046), 0.0015), 100);
        lay(to, bones, placed(bar, at, on(mid, 0.3465, 0.01).sub(at).normalize(), on(mid + 10, 0.3465, 0).sub(on(mid - 10, 0.3465, 0)).normalize()), NAVY, hang, plain(CLOTH));
    });
    await task.wait();
}

/** A short zip runs over the outside of her right sleeve, set in a pale frame. */
function zip(to: Sculpt, bones: Bones, arm: Arm): void {
    const path = (a: number): number => 0.164 + 0.020 * Math.sin((a - 20) / 130 * Math.PI);
    for (const [from, till, half, lift, k] of [[18, 146, 0.0085, 0.0030, 0], [27, 137, 0.0050, 0.0056, 1]]) {
        const at = (u: number, v: number): Around => { const a = mix(till, from, u); return { a, s: path(a) + mix(half, -half, v) }; };
        lay(to, bones, cloth(28, 4, (u, v) => { const q = at(u, v); return sleeveAt(arm, q.a, q.s, lift); }, 0.0018, 0.015, 0.10), k === 0 ? WHITE : DARK_ZIP, bones.sleeve(1, at), white);
    }
}

export async function buildCoat(rig: Rig, fig: Figure, to: Sculpt): Promise<void> {
    // From the bound pose to that of the drawings: her arms 16 degrees nearer to her sides, her elbows bent by 8.
    const turns = new Map<number, Matrix4>(), arms: Arm[] = [];
    for (const side of [1, -1]) {
        const tag = side === 1 ? "_l" : "_r", flat = new Vector3(side, 1, 1), about = (at: Vector3, turn: Matrix4): Matrix4 => new Matrix4().makeTranslation(at.x, at.y, at.z).multiply(turn).multiply(new Matrix4().makeTranslation(-at.x, -at.y, -at.z));
        const up = about(fig.shoulder.clone().multiply(flat), new Matrix4().makeRotationZ(-side * (HANGING - ARMS_DOWN) * Math.PI / 180)), low = about(fig.elbow.clone().multiply(flat).applyMatrix4(up), new Matrix4().makeRotationX(-ELBOWS * Math.PI / 180)).multiply(up);
        turns.set(rig.id.get("upperarm" + tag)!, up); turns.set(rig.id.get("lowerarm" + tag)!, low);
        arms.push(new Arm(fig, side, [up, low]));
    }
    const bones = bonesOf(rig, arms, turns);
    await skirtAndBack(to, bones);
    collar(to, bones);
    for (const k of [0, 1]) { await sleeve(to, bones, arms[k], k); }
    await markings(to, bones, arms[0]);
    zip(to, bones, arms[1]);
    await task.wait();
}
