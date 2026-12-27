import { Bone, Matrix4, Object3D, Quaternion, Vector3 } from "three";
import type { Segment } from "../model/sculpt";

/** Character-authored proportions, bind pose and segment end points. The names
 * belong to a humanoid rig convention; their measurements belong to the role. */
export type HumanoidRigProfile = {
    places: Readonly<Record<string,number[]>>;
    fingers: readonly string[];
    flat: number[][][];
    ease: number;
    openPose: (side:number,curl:number)=>Quaternion[][];
    armsDown: number;
    kneeBack: number;
    segmentEnds: Readonly<Record<string,number[]>>;
};
export type Rig = {
    bones: Map<string, Bone>;
    joints: Bone[];
    inverses: Matrix4[];
    segments: Segment[];
    /** Index of a bone by name. */
    id: Map<string, number>;
    /** How her fingers are folded in the bound pose: left, right. */
    grips: Quaternion[][][];
    /** The turns of the finger bones when the hands lie flat, for the clips. */
    flat: Map<string, Quaternion>;
    root: Bone;
};

/** Bones by name. */
export function bonesOf(root: Object3D): Map<string, Bone> {
    const bones = new Map<string, Bone>();
    root.traverse((o: Object3D): void => { if (o instanceof Bone) { bones.set(o.name, o); } });
    return bones;
}

export function turnWorld(bone: Bone, turn: Quaternion): void {
    const parent = bone.parent;
    if (parent === undefined || parent === null) { throw new Error("bone has no parent"); }
    const world = turn.clone().multiply(bone.getWorldQuaternion(new Quaternion()));
    bone.quaternion.copy(parent.getWorldQuaternion(new Quaternion()).invert().multiply(world));
    bone.updateMatrixWorld(true);
}

export type Chain = { name: string; parent: string; points: Vector3[] };

/** Bind a character's authored rest skeleton, optional hair/cloth chains, and
 * skin inverse matrices. Both reference and scratch roles use this factory. */
export function buildCharacterRig(profile:HumanoidRigProfile){
    function fingerPlace(name: string): Vector3 | undefined {
        const right = name.endsWith("_r"), f = profile.fingers.indexOf(name.split("_")[0]), k = Number(name.split("_")[1]) - 1;
        if (f < 0 || !(k >= 0 && k < 4)) { return undefined; }
        const at = new Vector3().fromArray(profile.flat[f][k]);
        if (right) { at.x = -at.x; }
        return at.add(placeOf(right ? "hand_r" : "hand_l")!);
    }

    function placeOf(name: string): Vector3 | undefined {
        const right = name.endsWith("_r"), p = profile.places[right ? name.slice(0, name.length - 2) + "_l" : name];
        return p === undefined ? undefined : new Vector3(right ? -p[0] : p[0], p[1], p[2]);
    }

    /** Where the arm joints lie in the bound pose. */
    function boundArms(): Map<string, Vector3> {
        const out = new Map<string, Vector3>(), down = profile.armsDown * Math.PI / 180, z = new Vector3(0, 0, 1);
        for (const tag of ["_l", "_r"]) {
            const top = placeOf("upperarm" + tag)!;
            for (const n of ["upperarm", "lowerarm", "hand"]) { out.set(n + tag, placeOf(n + tag)!.sub(top).applyAxisAngle(z, tag === "_l" ? -down : down).add(top)); }
        }
        return out;
    }

    /** Puts every joint in its place. Leaves the arms straight out. */
    function reshape(root: Object3D): Map<string, Bone> {
        const bones = bonesOf(root);
        const visit = (o: Object3D, inHand: boolean): void => {
            const place = placeOf(o.name), parent = o.parent;
            if (o instanceof Bone && place !== undefined && parent !== undefined && parent !== null) {
                o.position.copy(parent.worldToLocal(place));
            } else if (inHand && parent !== undefined && parent !== null) {
                const at = fingerPlace(o.name);
                if (at !== undefined) { o.position.copy(parent.worldToLocal(at)); }
            }
            o.updateMatrixWorld(true);
            const below = inHand || o.name === "hand_l" || o.name === "hand_r";
            for (const child of o.children) { visit(child, below); }
        };
        visit(root, false);
        root.updateMatrixWorld(true);
        return bones;
    }

    /** Two extra bones for each knee: one on the joint, one in the hollow behind it. The role animation may move them. */
    function kneeChains(): Chain[] {
        return ["l", "r"].map((tag: string): Chain => { const at = placeOf("calf_" + tag)!; return { name: "knee_" + tag, parent: "thigh_" + tag, points: [at, at.clone().add(new Vector3(0, 0, profile.kneeBack))] }; });
    }

    function buildRig(root: Object3D, own: Bone[], chains: Chain[]): Rig {
        root.updateMatrixWorld(true);
        const bones = reshape(root), joints = [...own];
        const down = profile.armsDown * Math.PI / 180, z = new Vector3(0, 0, 1), flat = new Map<string, Quaternion>(), rest = new Map<string, Quaternion>(), grips = [profile.openPose(1, profile.ease), profile.openPose(-1, profile.ease)];
        const each = (go: (name: string, side: number, f: number, k: number) => void): void => { for (let side = 0; side < 2; side++) { for (let f = 0; f < profile.fingers.length; f++) { for (let k = 0; k < 3; k++) { go(`${profile.fingers[f]}_0${k + 1}${side === 0 ? "_l" : "_r"}`, side, f, k); } } } };
        each((name) => { const b = bones.get(name)!; flat.set(name, b.quaternion.clone()); rest.set(name, b.getWorldQuaternion(new Quaternion())); });
        turnWorld(bones.get("upperarm_l")!, new Quaternion().setFromAxisAngle(z, -down));
        turnWorld(bones.get("upperarm_r")!, new Quaternion().setFromAxisAngle(z, down));
        root.updateMatrixWorld(true);
        // Both hands are bound at ease.
        each((name, side, f, k) => {
            const b = bones.get(name)!, above = b.parent!, turn = new Quaternion().setFromAxisAngle(z, side === 0 ? -down : down).multiply(grips[side][f][k]).multiply(rest.get(name)!);
            b.quaternion.copy(above.getWorldQuaternion(new Quaternion()).invert().multiply(turn));
            b.updateMatrixWorld(true);
        });
        for (const c of chains) {
            let above: Object3D = bones.get(c.parent)!;
            for (let i = 0; i < c.points.length; i++) {
                const b = new Bone();
                b.name = `${c.name}_${i}`;
                b.position.copy(above.worldToLocal(c.points[i].clone()));
                above.add(b);
                b.updateMatrixWorld(true);
                joints.push(b);
                bones.set(b.name, b);
                above = b;
            }
        }
        const id = new Map<string, number>(), segments: Segment[] = [], inverses: Matrix4[] = [];
        for (let i = 0; i < joints.length; i++) {
            const bone = joints[i];
            id.set(bone.name, i);
            inverses.push(bone.matrixWorld.clone().invert());
            const a = bone.getWorldPosition(new Vector3()), e = new Vector3(0, 0.03, 0).applyMatrix4(bone.matrixWorld);
            for (const child of bone.children) { if (child instanceof Bone) { e.copy(child.getWorldPosition(new Vector3())); break; } }
            const end=profile.segmentEnds[bone.name]; if(end!==undefined)e.fromArray(end);
            segments.push({ ax: a.x, ay: a.y, az: a.z, bx: e.x, by: e.y, bz: e.z });
        }
        return { bones, joints, inverses, segments, id, grips, flat, root: bones.get("root")! };
    }
    return {boundArms,reshape,kneeChains,buildRig};
}
