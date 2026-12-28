import { Color, Matrix4, Mesh, MeshStandardMaterial, Vector2, Vector3 } from "three";
import { task } from "clay";
import * as s from "clay/modeling";
import { GEAR } from "../drawing/toon";
import { BLUE, attach, on, plain } from "./kit";
import { Paint, Sculpt, Stamp } from "../../../base/model/sculpt";
import { flat, moved, slab } from "./wrap";

/**
 * Her sidearm, 210 mm long. It is drawn from its left side: x runs ahead to the muzzle, y up, z out of its flank, with the middle of the grip, where the
 * palm sits, at the origin. Baked by itself it points its muzzle along -Z, up along +Y, for her hand. `models/holster.ts` puts the same parts at her thigh.
 */
export type Piece = { m: Stamp; color: Color; paint: Paint };

const SLIDE = new Color(0x344155), FRAME = new Color(0x2b2f39), GRIP = new Color(0x23262e), LINE = new Color(0x0f1116), STEEL = new Color(0x7d8494), GLOW = new Color(0x9fd4ff);

const outline = (points: number[][], round = 0): s.Profile => s.poly(points.map((p: number[]) => new Vector2(p[0] / 1000, p[1] / 1000)), round);

/** Where the label on the frame lies on the sheet: x, y, width and height in its 2048 dots. */
const LABEL = [1184, 1604, 400, 64];

export async function pistolPieces(): Promise<Piece[]> {
    const out: Piece[] = [];
    /** A plate as thick as the gun is there, its long edges cut off aslant on both sides. */
    const body = (name: string, shape: s.Profile, thick: number, bevel: number, color: Color): void => {
        const part = s.extrude(name, shape, thick, { both: true });
        s.chamferEdges(part, bevel, ["top", "bottom"]);
        out.push({ m: flat(part), color, paint: plain(GEAR) });
    };
    /** The same plate on either flank, standing `rise` proud of a surface `half` from the middle. */
    const both = (name: string, shape: s.Profile, half: number, rise: number, bevel: number, color: Color, paint: Paint = plain(GEAR)): void => {
        const m = slab(name, shape, half - 0.0005, half + rise, bevel);
        out.push({ m, color, paint });
        out.push({ m: turned(m), color, paint });
    };
    body("slide", outline([[-23, 54], [-20, 81], [150, 81], [184, 71], [184, 56], [180, 50], [-19, 50]]), 0.0250, 0.0035, SLIDE);
    body("ridge", outline([[-12, 80], [-9, 85], [122, 85], [140, 80]]), 0.0130, 0.0015, FRAME);
    await task.wait();
    const guard = s.subtractProfiles(outline([[-20, 51], [172, 51], [168, 40], [94, 38], [78, 32], [72, 13], [64, 7.5], [26, 8], [18, 16], [-14, 40]]), outline([[27, 33], [70, 33], [66, 16], [63, 12.5], [30, 13], [23, 22]]));
    body("frame", guard, 0.0220, 0.0018, FRAME);
    body("grip", outline([[-21, 48], [26, 46], [22, 20], [12, -12], [4, -45], [-37, -40], [-26, -4], [-20, 14], [-31, 36]]), 0.0260, 0.0045, GRIP);
    body("base", outline([[7, -44], [5, -54], [-43, -48], [-39, -39]]), 0.0275, 0.0020, SLIDE);
    body("trigger", outline([[45, 36], [53, 36], [48, 27], [50, 16], [44, 15], [41, 28]]), 0.0060, 0.0010, STEEL);
    await task.wait();
    // A cell under the barrel, and the slit it lights.
    body("cell", outline([[92, 41], [170, 43], [164, 33], [102, 31]]), 0.0200, 0.0030, SLIDE);
    both("slitbed", outline([[64, 72], [146, 72], [152, 63], [70, 63]], 0.001), 0.0125, 0.0006, 0, LINE);
    // u above 2 says how strongly it glows (`src/player/paint/legs.ts`).
    both("slit", outline([[70, 69.4], [143, 69.4], [146.4, 65.6], [73.4, 65.6]]), 0.0125, 0.0011, 0, GLOW, (p) => { plain(GEAR, 0.95)(p); p.u = 2.9; });
    both("cellslit", outline([[108, 38], [156, 39], [154, 36], [110, 35]]), 0.0100, 0.0010, 0, BLUE);
    await task.wait();
    // Notches to grasp the slide by, the line under it, panels on the grip.
    s.detail(4, () => {
        for (let i = 0; i < 5; i++) { const x = -13 + i * 7; both(`notch${i}`, outline([[x, 55], [x + 3, 55], [x + 6, 77], [x + 3, 77]]), 0.0125, 0.0005, 0, LINE); }
        both("under", outline([[-19, 52], [181, 52], [180, 50], [-19, 50]]), 0.0125, 0.0004, 0, LINE);
        both("panel", outline([[-15, 34], [18, 32], [14, 14], [4, -30], [-25, -27], [-14, 4], [-10, 16]]), 0.0130, 0.0014, 0.0008, FRAME);
        both("stud", s.atProfile(s.circle(0.0060), { x: 0.0380, y: 0.0430 }), 0.0110, 0.0016, 0.0006, STEEL);
        both("safety", outline([[-4, 47], [12, 47], [10, 41], [-2, 41]]), 0.0110, 0.0030, 0.0008, STEEL);
        // Sights and muzzle.
        body("front", outline([[128, 80], [138, 80], [136, 88], [131, 88]]), 0.0035, 0.0006, FRAME);
        body("rear", outline([[-10, 84], [2, 84], [-1, 91], [-9, 91]]), 0.0160, 0.0010, FRAME);
    });
    const ring = s.at(s.tube("muzzle", 0.0150, 0.0088, 0.0030), { ry: 90, x: 0.1828, y: 0.0635 }), bore = s.at(s.cylinder("bore", 0.0092, 0.0012), { ry: 90, x: 0.1836, y: 0.0635 });
    out.push({ m: flat(ring), color: STEEL, paint: plain(GEAR) }, { m: flat(bore), color: LINE, paint: plain(GEAR, 0.1) });
    await task.wait();
    // Her ship's number on both flanks, the right way round on each.
    for (const side of [1, -1]) {
        const m = slab(`label${side}`, outline([[56, 48], [84, 48], [84, 43.5], [56, 43.5]]), 0.0106, 0.0113);
        const paint: Paint = (p) => { const x = side === 1 ? (p.x - 0.056) / 0.028 : (0.084 - p.x) / 0.028, y = (p.y - 0.0435) / 0.0045; plain(GEAR)(p); p.u = (LABEL[0] + x * LABEL[2]) / 2048; p.v = 1 - (LABEL[1] + (1 - y) * LABEL[3]) / 2048; };
        // The paint reads the place in the gun's own axes, so it is laid on before the gun is moved.
        out.push({ m: labelled(side === 1 ? m : turned(m), paint), color: FRAME, paint: (p) => { const u = p.u, v = p.v; plain(GEAR)(p); p.u = u; p.v = v; } });
    }
    return out;
}

/** The other flank of a plate that lies on one. */
function turned(m: Stamp): Stamp {
    const out: Stamp = { position: m.position.slice(), normal: m.normal.slice(), uv: m.uv.slice(), index: [] };
    for (let i = 2; i < out.position.length; i += 3) { out.position[i] = -out.position[i]; out.normal[i] = -out.normal[i]; }
    for (let t = 0; t < m.index.length; t += 3) { out.index.push(m.index[t], m.index[t + 2], m.index[t + 1]); }
    return out;
}

/** Writes the places a paint gives into the shape's own uv. */
export function labelled(m: Stamp, paint: Paint): Stamp {
    for (let i = 0; i < m.position.length / 3; i++) {
        const p = { x: m.position[i * 3], y: m.position[i * 3 + 1], z: m.position[i * 3 + 2], nx: 0, ny: 0, nz: 1, u: 0, v: 0, r: 0, g: 0, b: 0, a: 1 };
        paint(p);
        m.uv[i * 2] = p.u; m.uv[i * 2 + 1] = p.v;
    }
    return m;
}

/** Puts the gun together somewhere: `by` moves it from the axes it is drawn in. */
export async function layPistol(to: Sculpt, bone: number, by: Matrix4): Promise<void> {
    for (const p of await pistolPieces()) { attach(to, moved(p.m, by), p.color, on(bone), p.paint); }
}

export default async function bake(): Promise<Mesh> {
    s.units("m");
    const gun = new Sculpt([]), ahead = new Vector3(0, 0, -1), up = new Vector3(0, 1, 0);
    await layPistol(gun, 0, new Matrix4().makeBasis(ahead, up, ahead.clone().cross(up)));
    const material = new MeshStandardMaterial({ vertexColors: true });
    // Not "Pistol": that is the one in the holster, which she must be able to find by its name.
    material.name = "Sidearm";
    const mesh = new Mesh(gun.geometry(false), material);
    mesh.name = "Sidearm";
    return mesh;
}
