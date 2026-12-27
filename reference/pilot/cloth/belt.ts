import { Color, Vector2, Vector3 } from "three";
import { task } from "clay";
import * as s from "clay/modeling";
import { CLOTH, GEAR } from "../drawing/toon";
import { slope } from "../../../base/model/form";
import { Hang, TAU, attach, on, plain } from "../model/kit";
import { strapEnd } from "./holster";
import { labelled } from "../model/pistol";
import { Rig } from "../pose/rig";
import { Paint, Sculpt, Stamp, mix } from "../../../base/model/sculpt";
import { Trousers } from "./trousers";
import { Skin, flat, laidOn, reach, slab, sliced } from "../model/wrap";

/** The wide belt with its buckle, and the straps that hang from it down to the holster (`models/holster.ts`). */

export const WEB = new Color(0x403d4a), DARK = new Color(0x121318), STEEL = new Color(0x8c909d), PALE = new Color(0xa5a8b4), STRAP = new Color(0x34363e);
const SEAM = new Color(0x10131c);

/** A strip of surface round her: x runs along its middle line in metres, y across it. */
export type Strip = { skin: Skin; long: number };

/** Lays a strip along points of the cloth, `lift` metres off it. A `closed` one runs on past its end. */
export function strip(t: Trousers, points: Vector3[], lift: number, closed = false): Strip {
    const far: number[] = [0], n = points.length;
    for (let i = 1; i < n; i++) { far.push(far[i - 1] + points[i].distanceTo(points[i - 1])); }
    const long = far[n - 1], out = new Vector3(), way = new Vector3(), over = new Vector3();
    const at = (x: number): Vector3 => {
        const q = closed ? ((x % long) + long) % long : x;
        let i = 0;
        while (i < n - 2 && far[i + 1] < q) { i += 1; }
        const f = (q - far[i]) / (far[i + 1] - far[i]);
        return points[i].clone().addScaledVector(points[i + 1].clone().sub(points[i]), f);
    };
    const skin: Skin = (x, y) => {
        const p = at(x);
        way.copy(at(x + 0.004)).sub(at(x - 0.004)).normalize();
        slope(t.field, p.x, p.y, p.z, out);
        over.crossVectors(out, way).normalize();
        const q = t.onto(p.addScaledVector(over, y), lift);
        slope(t.field, q.x, q.y, q.z, out);
        return { at: q, out: out.clone() };
    };
    return { skin, long };
}

const box = (x0: number, x1: number, y0: number, y1: number, round = 0): s.Profile => s.atProfile(s.rect(x1 - x0, y1 - y0, round), { x: (x0 + x1) / 2, y: (y0 + y1) / 2 });
const shape = (points: number[][], round = 0): s.Profile => s.poly(points.map((p: number[]) => new Vector2(p[0] / 1000, p[1] / 1000)), round);

/** Reads a drawing off the sheet: the plate from x0, y0, `w` by `h` metres, shows the dots at `place` (x, y, width, height of 2048). */
function print(m: Stamp, x0: number, y0: number, w: number, h: number, place: number[]): Stamp {
    return labelled(m, (p) => { p.u = (place[0] + (p.x - x0) / w * place[2]) / 2048; p.v = 1 - (place[1] + (1 - (p.y - y0) / h) * place[3]) / 2048; });
}
const printed: Paint = (p) => { const u = p.u, v = p.v; plain(GEAR)(p); p.u = u; p.v = v; };

/** A strap: webbing with a dark edge line and a row of stitches' worth of groove along both sides. */
function webbing(name: string, x0: number, x1: number, half: number, thick: number, step: number): { m: Stamp; line: Stamp } {
    const m = sliced(slab(name, box(x0, x1, -half, half), -0.0025, thick, 0.0007), 0, step), groove = half - 0.0042;
    const line = sliced(slab(name + "line", s.addProfiles(box(x0, x1, groove - 0.0005, groove + 0.0004), box(x0, x1, -groove - 0.0004, -groove + 0.0005)), thick - 0.0004, thick + 0.0002), 0, step);
    return { m, line };
}

export async function buildBelt(rig: Rig, t: Trousers, to: Sculpt): Promise<void> {
    const pelvis = on(rig.id.get("pelvis")!), put = (m: Stamp, color: Color, hang: Hang = pelvis, paint: Paint = plain(GEAR)): void => { attach(to, m, color, hang, paint); };
    // Lower in front than behind. The line starts at the middle of her back, so that x is 0 in front.
    const round: Vector3[] = [], N = 120;
    for (let i = 0; i <= N; i++) { const a = (i / N - 0.5) * TAU; round.push(t.hip(a, 0.9690 + 0.0125 * (1 - Math.cos(a)), 0)); }
    await task.wait();
    const whole = strip(t, round, 0.0030, true), half = whole.long / 2, belt: Skin = (x, y) => whole.skin(x + half, y);
    const lay = (m: Stamp, color: Color, paint: Paint = plain(GEAR)): void => { put(laidOn(m, belt), color, pelvis, paint); };
    const web = webbing("belt", -half, half, 0.0235, 0.0036, 0.014);
    lay(web.m, WEB);
    lay(web.line, DARK);
    await task.wait();
    // The emblem and the ship's name, right of the middle.
    lay(print(sliced(slab("beltprint", box(-0.0925, 0.0075, -0.0150, 0.0150), 0.0030, 0.0040), 0, 0.014), -0.0925, -0.0150, 0.100, 0.030, [16, 1808, 800, 240]), WEB, printed);
    // Loops of steel. The free end of the belt is tucked through the one by the buckle.
    lay(sliced(slab("tail", box(0.0330, 0.0640, -0.0215, 0.0215), 0.0030, 0.0056, 0.0008), 0, 0.014), WEB);
    lay(slab("tailend", box(0.0605, 0.0628, -0.0215, 0.0215), 0.0050, 0.0060), DARK);
    for (const [i, x] of [-0.3350, -0.2150, -0.1100, 0.0195, 0.2250, 0.3350].entries()) {
        lay(sliced(slab(`loopline${i}`, box(x - 0.0083, x + 0.0083, -0.0274, 0.0274), -0.0025, 0.0046), 0, 0.008), DARK);
        lay(sliced(slab(`loop${i}`, box(x - 0.0072, x + 0.0072, -0.0265, 0.0265), -0.0020, 0.0080, 0.0016), 0, 0.008), STEEL);
    }
    await task.wait();
    // The buckle: a frame the webbing runs through, and the two halves that snap together.
    const frame = (x: number, name: string): void => {
        const ring = s.subtractProfiles(box(x, x + 0.0290, -0.0262, 0.0262, 0.0030), box(x + 0.0058, x + 0.0205, -0.0192, 0.0192, 0.0015));
        lay(sliced(slab(name + "line", s.offset(box(x, x + 0.0290, -0.0262, 0.0262, 0.0030), 0.0011), -0.0025, 0.0050), 0, 0.010), DARK);
        lay(sliced(slab(name, ring, 0.0030, 0.0092, 0.0014), 0, 0.010), PALE);
        lay(slab(name + "bar", box(x + 0.0118, x + 0.0142, -0.0200, 0.0200), 0.0040, 0.0066), WEB);
    };
    frame(0.0715, "slide");
    const claw = [[98, 24], [105, 24], [110, 17], [128, 17], [134, 25.5], [152, 25.5], [152, -25.5], [134, -25.5], [128, -16], [110, -16], [105, -24], [98, -24]];
    lay(sliced(slab("clawline", s.offset(shape(claw), 0.0011), -0.0025, 0.0060), 0, 0.010), DARK);
    lay(sliced(slab("claw", shape(claw), 0.0030, 0.0110, 0.0018), 0, 0.010), PALE);
    await task.wait();
    for (const side of [1, -1]) {
        // The prongs one presses, in the notches above and below.
        lay(sliced(slab(`prong${side}`, shape([[107, 18 * side], [131, 18 * side], [128, 22.5 * side], [111, 22.5 * side]]), 0.0030, 0.0078, 0.0010), 0, 0.010), STEEL);
        lay(sliced(slab(`seam${side}`, shape([[111, 12.2 * side], [150, 12.2 * side], [150, 11.2 * side], [111, 11.2 * side]]), 0.0100, 0.0112), 0, 0.010), STEEL);
    }
    lay(slab("parting", box(0.1335, 0.1346, -0.0240, 0.0240), 0.0100, 0.0113), DARK);
    frame(0.1560, "keeper");
    await task.wait();

    // The seam down the middle of the trousers, from the belt in front to the belt behind.
    const middle: Vector3[] = [];
    for (let i = 0; i <= 44; i++) { const a = mix(-0.50, Math.PI + 0.62, i / 44); middle.push(reach(t.field, new Vector3(0, 0.930, 0.022), new Vector3(0, -Math.sin(a), Math.cos(a)), 0, 0.16)); }
    const seam = strip(t, middle, 0);
    put(laidOn(sliced(slab("seam", box(0, seam.long, -0.0005, 0.0005), -0.0010, 0.0003), 0, 0.007), seam.skin), SEAM, t.hang, plain(CLOTH));

    // A bent triangle of steel under the belt, and the fitting that holds it.
    const drop = 0.9425;
    const front: Skin = (x, y) => { const out = new Vector3(), at = t.onto(new Vector3(x, y, 0.105), 0.0030); slope(t.field, at.x, at.y, at.z, out); return { at, out }; };
    s.detail(8, () => {
        const wire = s.wire("ring", new s.Path([[0.0275, drop + 0.003], [0.0490, drop - 0.0295], [0.0730, drop - 0.0010]].map((p: number[]) => new Vector3(p[0], p[1], 0.0022)), true), { diameter: 0.0036, fillet: 0.0025, closed: true });
        put(laidOn(sliced(flat(wire), 0, 0.012), front), PALE);
    });
    put(laidOn(slab("fitting", shape([[56, 947], [74, 947], [75, 937], [68, 934], [58, 938]]), -0.0020, 0.0056, 0.0010), front), STEEL);

    // From the ring down to the holster, straight as seen from the front.
    const way: Vector3[] = [], end = strapEnd(t);
    for (let i = 0; i <= 30; i++) { const f = i / 30; way.push(reach(t.field, new Vector3(mix(0.0660, end.x, f), mix(0.9300, end.y, f), 0.020), new Vector3(0, 0, 1), 0, 0.12)); }
    const down = strip(t, way, 0.0010);
    const strapWeb = webbing("drop", 0, down.long, 0.0132, 0.0030, 0.010);
    const hung = (m: Stamp, color: Color, paint: Paint = plain(GEAR)): void => { put(laidOn(m, down.skin), color, t.hang, paint); };
    hung(strapWeb.m, STRAP);
    hung(strapWeb.line, DARK);
    hung(print(sliced(slab("dropprint", box(0.0160, 0.0880, -0.0060, 0.0060), 0.0025, 0.0033), 0, 0.010), 0.0160, -0.0060, 0.072, 0.012, [1184, 1296, 576, 96]), STRAP, printed);
    hung(sliced(slab("dropend", box(down.long - 0.0150, down.long, -0.0142, 0.0142), 0.0010, 0.0050, 0.0010), 0, 0.010), STRAP);
    hung(slab("dropline", box(down.long - 0.0166, down.long - 0.0150, -0.0136, 0.0136), 0.0020, 0.0036), DARK);
    await task.wait();

    // Round the thigh, higher outside than inside. x is 0 in front and grows outward.
    const loop: Vector3[] = [];
    for (let i = 0; i <= 72; i++) { const a = (i / 72 - 0.5) * TAU; loop.push(t.leg(a, 0.7560 + 0.0135 * Math.sin(a) - 0.0040 * Math.cos(a), 0)); }
    await task.wait();
    const thigh = strip(t, loop, 0.0010, true), mid = thigh.long / 2, garter: Skin = (x, y) => thigh.skin(x + mid, y);
    const tied = (m: Stamp, color: Color, paint: Paint = plain(GEAR)): void => { put(laidOn(m, garter), color, t.hang, paint); };
    const garterWeb = webbing("garter", -mid, mid, 0.0140, 0.0030, 0.012);
    tied(garterWeb.m, STRAP);
    tied(garterWeb.line, DARK);
    await task.wait();
    tied(sliced(slab("garterend", box(-0.0900, -0.0220, -0.0146, 0.0146), 0.0010, 0.0050, 0.0010), 0, 0.012), STRAP);
    tied(slab("garterline", box(-0.0220, -0.0206, -0.0140, 0.0140), 0.0020, 0.0036), DARK);
    tied(print(sliced(slab("garterprint", box(-0.0180, 0.0600, -0.0060, 0.0060), 0.0025, 0.0033), 0, 0.012), -0.0180, -0.0060, 0.078, 0.012, [1184, 1408, 624, 96]), STRAP, printed);
    tied(print(sliced(slab("endprint", box(-0.0560, -0.0440, -0.0060, 0.0060), 0.0045, 0.0053), 0, 0.012), -0.0560, -0.0060, 0.012, 0.012, [1824, 1408, 96, 96]), STRAP, printed);
    await task.wait();
}
