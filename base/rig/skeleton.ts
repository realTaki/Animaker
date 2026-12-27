import {Bone,Group,Quaternion} from "three";
export function buildSkeleton(rows:ReadonlyArray<readonly [string,string,number[]]>, mirrorSuffix: readonly [string,string] | null=null): { root: Group; bones: Bone[] } {
    const root = new Group(), bones: Bone[] = [], made = new Map<string, Bone>();
    const add = (name: string, above: string, turn: Quaternion): void => {
        const b = new Bone();
        b.name = name;
        b.quaternion.copy(turn.normalize());
        if(made.has(name)||above && !made.has(above))throw Error("Duplicate or out-of-order joint: "+name);
        (made.get(above) ?? root).add(b);
        made.set(name, b);
        bones.push(b);
    };
    for (const [name, above, [x, y, z, w]] of rows) {
        add(name, above, new Quaternion(x, y, z, w));
        if (mirrorSuffix && name.endsWith(mirrorSuffix[0])) { const [l,r]=mirrorSuffix;add(name.slice(0,-l.length)+r, above.endsWith(l) ? above.slice(0,-l.length)+r : above, new Quaternion(x, -y, -z, w)); }
    }
    root.updateMatrixWorld(true);
    return { root, bones };
}
