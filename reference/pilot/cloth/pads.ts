import { Color, Vector2, Vector3 } from "three";
import { task } from "clay";
import * as s from "clay/modeling";
import { GEAR } from "../drawing/toon";
import { slope } from "../../../base/model/form";
import { attach, plain } from "../model/kit";
import { Paint, Sculpt, Stamp, stamp } from "../../../base/model/sculpt";
import { Trousers } from "./trousers";
import { Skin, eased, laidOn, mirrored, reach, slab, sliced } from "../model/wrap";

/** Knee pads: cut plates over the kneecap, a smaller one below it, and a light pod on each side of the joint. They are carried like the cloth under them, so they fold round the knee with it. */

const PLATE = new Color(0x3e444f), LOWER = new Color(0x282c36), DARK = new Color(0x14161c), INSET = new Color(0x36445f), POD = new Color(0xa3a6b2);
/** Middle of the pad across her left leg. */
const MIDDLE = 0.0705;

export async function buildPads(t: Trousers, to: Sculpt): Promise<void> {
    const parts: { m: Stamp; color: Color }[] = [];
    /** The front of the trousers, `x` outward from the middle of the pad. */
    const cloth = (x: number, y: number): number => reach(t.field, new Vector3(MIDDLE + x, y, 0.008), new Vector3(0, 0, 1), 0, 0.10).z;
    /** Corners of a cut stone: outward, height, how far in front of the cloth or, above 0.02, of her middle. The inner side mirrors the outer one. */
    const stone = (name: string, corners: number[][], swell: number): s.Part => {
        const points: Vector3[] = [];
        for (const c of corners) {
            for (const side of [1, -1]) {
                const x = MIDDLE + c[0] * side * (1 + swell * 14), z = (c[2] > 0.02 ? c[2] : cloth(c[0] * side, c[1]) + c[2]) + swell;
                // Each corner goes on into the leg, which gives the plate an edge to catch the light.
                points.push(new Vector3(x, -z, c[1]), new Vector3(x, -z + 0.010, c[1]));
            }
        }
        return s.hull(name, points);
    };
    const main = [[0.0170, 0.6005, 0.0680], [0.0222, 0.5950, 0.0030], [0.0385, 0.5530, 0.0018], [0.0385, 0.5400, 0.0018], [0.0262, 0.5340, 0.0680], [0.0132, 0.4800, 0.0490], [0.0165, 0.4835, 0.0030]];
    const below = [[0.0200, 0.5100, 0.0025], [0.0325, 0.4970, 0.0022], [0.0300, 0.4845, 0.0022], [0.0180, 0.4840, 0.0040], [0.0125, 0.4450, 0.0036], [0.0145, 0.4470, 0.0020]];
    parts.push({ m: stamp(eased(stone("kneeplate", main, 0), 0.0013, 12)), color: PLATE });
    parts.push({ m: stamp(eased(stone("shinplate", below, 0), 0.0010, 12)), color: LOWER });
    await task.wait();
    // The blue insets are cut out of the same stone, only a little larger, and so is the dark line round them.
    const inset = [[0.0360, 0.5630], [0.0300, 0.5580], [0.0270, 0.5440], [0.0318, 0.5295], [0.0420, 0.5380], [0.0420, 0.5560]].map((c: number[]) => new Vector2(c[0], c[1]));
    for (const side of [1, -1]) {
        for (const [wider, swell, color] of [[0.0011, 0.0004, 0], [0, 0.0009, 1]]) {
            const outline = s.offset(s.poly(inset.map((c: Vector2) => new Vector2(MIDDLE + c.x * side, c.y))), wider);
            // Stands upright and reaches forward through the plate.
            const bar = s.at(s.extrude(`inset${side}${color}`, outline, 0.05), { rx: 90, y: -0.030 });
            parts.push({ m: stamp(s.intersect(stone(`gem${side}${color}`, main, swell), bar)), color: color === 1 ? INSET : DARK });
        }
        await task.wait();
        // The pods lie on the sides of the knee: `x` goes ahead, `y` is the height.
        const beside: Skin = (x, y) => {
            const at = reach(t.field, new Vector3(0.074, y, x + 0.005), new Vector3(side, 0, 0), 0, 0.10), out = new Vector3();
            slope(t.field, at.x, at.y, at.z, out);
            return { at, out };
        };
        const shape = [[0.0320, 0.5230], [0.0290, 0.5310], [0.0130, 0.5340], [0.0085, 0.5250], [0.0085, 0.4980], [0.0180, 0.4760], [0.0290, 0.4870]], lens = [[0.0270, 0.5170], [0.0170, 0.5290], [0.0130, 0.5240], [0.0140, 0.5110], [0.0235, 0.4990], [0.0275, 0.5040]];
        const outline = s.poly(shape.map((c: number[]) => new Vector2(c[0], c[1]))), eye = s.poly(lens.map((c: number[]) => new Vector2(c[0], c[1])));
        parts.push({ m: laidOn(sliced(slab(`pod${side}`, outline, -0.004, 0.0048, 0.0018), 1, 0.008), beside), color: LOWER });
        parts.push({ m: laidOn(sliced(slab(`rim${side}`, s.offset(eye, 0.0011), 0, 0.0052), 1, 0.008), beside), color: DARK });
        parts.push({ m: laidOn(sliced(slab(`lens${side}`, eye, 0, 0.0062, 0.0009), 1, 0.008), beside), color: POD });
        await task.wait();
    }
    for (const p of parts) {
        const m = sliced(p.m, 1, 0.012);
        // Faces that look down are painted darker.
        const paint: Paint = plain(GEAR, 0.5, (q) => { if (p.color === PLATE && q.ny < -0.12) { q.r = LOWER.r; q.g = LOWER.g; q.b = LOWER.b; } });
        attach(to, m, p.color, t.hang, paint);
        attach(to, mirrored(m), p.color, t.hang, paint);
    }
    await task.wait();
}
