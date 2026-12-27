import type {Color} from "three";
import {table} from "./form";
import {clamp,type Sculpt,type Stamp,type Paint} from "./sculpt";

/** Which bones carry a point, and how much. The four strongest are kept. */
export class Load {
    private readonly bones: number[] = [];
    private readonly shares: number[] = [];
    clear(): void { this.bones.length = 0; this.shares.length = 0; }
    add(bone: number, share: number): void { if (share > 0.001) { this.bones.push(bone); this.shares.push(share); } }
    write(joints: number[], weights: number[]): void {
        let total = 0;
        const from = joints.length;
        for (let k = 0; k < 4; k++) {
            let best = -1;
            for (let i = 0; i < this.shares.length; i++) { if (this.shares[i] > 0 && (best < 0 || this.shares[i] > this.shares[best])) { best = i; } }
            if (best < 0) { joints.push(0); weights.push(0); continue; }
            joints.push(this.bones[best]); weights.push(this.shares[best]); total += this.shares[best];
            this.shares[best] = 0;
        }
        for (let k = 0; k < 4; k++) { weights[from + k] /= Math.max(1e-9, total); }
    }
}
export type Hang = (x: number, y: number, z: number, u: number, v: number, load: Load) => void;

/** Put a shape on the skeleton, `hang` saying which bones carry each point. */
export function attach(to: Sculpt, shape: Stamp, color: Color, hang: Hang, paint: Paint): void {
    const joints: number[] = [], weights: number[] = [], load = new Load(), n = shape.position.length / 3;
    for (let i = 0; i < n; i++) {
        load.clear();
        hang(shape.position[i * 3], shape.position[i * 3 + 1], shape.position[i * 3 + 2], shape.uv[i * 2], shape.uv[i * 2 + 1], load);
        load.write(joints, weights);
    }
    to.skinned(shape, joints, weights, color, paint);
}
export function on(bone: number): Hang { return (_x, _y, _z, _u, _v, load) => { load.add(bone, 1); }; }

/** A table made quick to read: 400 steps of it. */
export function quick(rows: number[][], column: number): (x: number) => number {
    const lo = rows[0][0], hi = rows[rows.length - 1][0], out = new Float32Array(402);
    for (let i = 0; i < 402; i++) { out[i] = table(rows, lo + (hi - lo) * i / 400, column); }
    return (x) => { const t = clamp((x - lo) / (hi - lo), 0, 1) * 400, i = Math.floor(t); return out[i] + (out[i + 1] - out[i]) * (t - i); };
}
