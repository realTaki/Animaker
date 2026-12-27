import { Color, Matrix4, Vector2, Vector3 } from "three";
import { task } from "clay";
import * as s from "clay/modeling";
import { GEAR } from "../drawing/toon";
import { Figure } from "../model/figure";
import { slope } from "../../../base/model/form";
import { attach, on, plain } from "../model/kit";
import { layPistol } from "../model/pistol";
import { Rig } from "../pose/rig";
import { Sculpt, Stamp } from "../../../base/model/sculpt";
import { Trousers, trousersOf } from "./trousers";
import { flat, moved, slab } from "../model/wrap";

/** What hangs at her left thigh: the holster and, behind it, a small canister. Both are stiff and ride on the thigh bone. */

const SHELL = new Color(0x2a2d37), FACE = new Color(0x3f424e), DARK = new Color(0x111319), MOUNT = new Color(0x5a606e), STUD = new Color(0x4f6596), CLASP = new Color(0x465674), CAN = new Color(0x2a3444), LID = new Color(0x242c3a);

/** A place on the outside of the thigh: x toward her back, y up along the leg, z out of it. `a` is the way round from the front. */
function seat(t: Trousers, a: number, low: number, high: number, out: number): Matrix4 {
    const up = t.leg(a, high, 0).sub(t.leg(a, low, 0)).normalize(), at = t.leg(a, (low + high) / 2, 0), away = new Vector3();
    slope(t.field, at.x, at.y, at.z, away);
    away.addScaledVector(up, -away.dot(up)).normalize();
    return new Matrix4().makeBasis(new Vector3().crossVectors(up, away), up, away).setPosition(at.x + away.x * out, at.y + away.y * out, at.z + away.z * out);
}
const holsterSeat = (t: Trousers): Matrix4 => seat(t, 1.30, 0.665, 0.815, -0.003);
/** Where the strap from the belt meets the bracket at the holster's front edge. */
export function strapEnd(t: Trousers): Vector3 { return new Vector3(-0.0330, 0.0900, 0).applyMatrix4(holsterSeat(t)); }

const shape = (points: number[][], round = 0): s.Profile => s.poly(points.map((p: number[]) => new Vector2(p[0] / 1000, p[1] / 1000)), round);

export async function buildHolster(rig: Rig, t: Trousers, to: Sculpt): Promise<void> {
    const thigh = on(rig.id.get("thigh_l")!), here = holsterSeat(t), put = (m: Stamp, color: Color, by: Matrix4 = here): void => { attach(to, moved(m, by), color, thigh, plain(GEAR)); };
    // Its outline, from the front of the mouth round the tip.
    const rim = shape([[-26, 81], [-28, 12], [-25, -38], [-3, -77], [25, -36], [29, 4], [32, 14], [32, 36], [27, 46], [25, 60], [25, 81]], 0.003), face = shape([[-20, 76], [-21, 12], [-18.5, -35], [-3, -63], [18.5, -33], [22, 6], [20, 42], [19, 76]]);
    put(slab("holster", rim, -0.0070, 0.0215, 0.0026), SHELL);
    put(slab("holsterline", s.offset(face, 0.0012), 0.0205, 0.0227), DARK);
    put(slab("holsterface", face, 0.0205, 0.0265, 0.0024), FACE);
    await task.wait();
    // A rib down its middle, the mouth, two screws and the thumb stud.
    put(slab("rib", shape([[-7, 60], [-7, -30], [-3, -44], [1, -30], [1, 60]]), 0.0255, 0.0278, 0.0010), SHELL);
    put(slab("mouth", shape([[-26, 83], [25, 83], [25, 77], [-26, 77]]), -0.0070, 0.0282, 0.0010), SHELL);
    put(slab("mouthline", shape([[-26, 77], [25, 77], [25, 75.8], [-26, 75.8]]), -0.0070, 0.0272), DARK);
    s.detail(10, () => {
        for (const [i, y] of [[0, 52], [1, -22]]) { put(flat(s.at(s.cylinder(`screw${i}`, 0.0052, 0.0020), { x: 0.0095, y: y / 1000, z: 0.0258 })), MOUNT); }
        const oval = s.atProfile(s.ellipse(0.0120, 0.0210), { x: 0.0235, y: 0.0240 });
        put(slab("studline", s.offset(oval, 0.0012), 0.0100, 0.0240), DARK);
        put(slab("stud", oval, 0.0100, 0.0278, 0.0014), STUD);
    });
    // The clasp that holds the slide, and its catch.
    const clasp = shape([[-15, 98], [5, 98], [6, 74], [2, 66], [2, 55], [-12, 55], [-12, 66], [-16, 74]]);
    put(slab("claspline", s.offset(clasp, 0.0012), 0.0200, 0.0288), DARK);
    put(slab("clasp", clasp, 0.0200, 0.0312, 0.0016), CLASP);
    put(slab("catch", shape([[-12, 88], [2, 88], [2, 80], [-12, 80]]), 0.0300, 0.0324, 0.0006), DARK);
    // The bracket at its front edge, where the strap from the belt ends.
    put(slab("bracketline", s.offset(shape([[-46, 92], [-26, 100], [-20, 62], [-32, 58]]), 0.0011), -0.0060, 0.0125), SHELL);
    put(slab("bracket", shape([[-46, 92], [-26, 100], [-20, 62], [-32, 58]]), -0.0060, 0.0150, 0.0014), MOUNT);
    await task.wait();
    // The canister: round, with a lid below and two bands.
    const can = seat(t, 2.02, 0.675, 0.785, 0.0130);
    s.detail(20, () => {
        const round = (name: string, wide: number, from: number, to1: number, color: Color, bevel = 0): void => { const part = s.cylinder(name, wide, to1 - from); if (bevel > 0) { s.chamfer(part, bevel, "all"); } put(flat(s.at(part, { rx: -90, y: from })), color, can); };
        round("can", 0.0330, -0.0340, 0.0520, CAN, 0.0025);
        round("canlid", 0.0365, -0.0560, -0.0320, LID, 0.0025);
        round("canline", 0.0372, -0.0318, -0.0302, DARK);
        round("canband", 0.0345, 0.0060, 0.0100, LID);
        round("cantop", 0.0350, 0.0440, 0.0500, LID, 0.0010);
        put(slab("canclip", shape([[-6, 40], [6, 40], [6, -22], [-6, -22]]), 0.0140, 0.0185, 0.0012), LID, can);
    });
    await task.wait();
}

/** The pistol in the holster: muzzle down, its sights toward her front. A mesh of its own, so that it can be hidden while she holds the other one. */
export async function buildPistol(rig: Rig, fig: Figure, to: Sculpt): Promise<void> {
    const down = new Vector3(0, -1, 0), ahead = new Vector3(-1, 0, 0), inside = new Matrix4().makeBasis(down, ahead, down.clone().cross(ahead)).setPosition(0.0590, 0.1420, 0.0085);
    await layPistol(to, rig.id.get("thigh_l")!, holsterSeat(trousersOf(rig, fig)).multiply(inside));
}
