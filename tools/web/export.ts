import {Bone,Material,SkinnedMesh} from "three";
import {bindLidSurface} from "../../base/model/lid-material";
import {bindRigidPart} from "../../base/model/rigid-part";
import {pilotFixedEyes,pilotFaceSkin} from "../../reference/pilot/model/fixed-optics";
import { portableScene } from "./export-safety";
import {join} from "node:path";
import { writeFile } from "node:fs/promises";
import { GLTFExporter } from "three/addons/exporters/GLTFExporter.js";
import bake from "../../reference/pilot/model/pilot";

// GLTFExporter uses the browser FileReader API for binary GLB assembly.
class BlobReader {
    result: ArrayBuffer | string | null = null;
    onloadend?: () => void;
    onerror?: (e: unknown) => void;
    readAsArrayBuffer(blob: Blob) {
        blob.arrayBuffer().then(
            (data) => {
                this.result = data;
                this.onloadend?.();
            },
            (e) => this.onerror?.(e),
        );
    }
    readAsDataURL(blob: Blob) {
        blob.arrayBuffer().then(
            (data) => {
                this.result = `data:${blob.type};base64,${Buffer.from(data).toString("base64")}`;
                this.onloadend?.();
            },
            (e) => this.onerror?.(e),
        );
    }
}
Object.defineProperty(globalThis, "FileReader", { value: BlobReader, configurable: true });
const { root, animations } = await bake();
root.updateMatrixWorld(true);
const fixed=process.argv.includes("--fixed"),portable = fixed||process.argv.includes("--portable");
// Hair RGB stores strand coordinates. Use the pilot's flat navy from paint/hair.ts.
const model = portable ? portableScene(root, animations, new Map([["Hair", [0.0385, 0.049, 0.118] as const]])) : root;
if(fixed){const face=model.getObjectByName("Face") as SkinnedMesh,head=model.getObjectByName("Head") as Bone;
 const eyes=pilotFixedEyes(),neutral=face.geometry;face.geometry=eyes.carve(neutral,pilotFaceSkin);face.updateMorphTargets();const fixedParts=eyes.portable();bindLidSurface(fixedParts,neutral,face.material as Material,pilotFaceSkin);bindRigidPart(fixedParts,face,head);model.updateMatrixWorld(true);}
const glb = await new GLTFExporter().parseAsync(model, { binary: true, animations });
const data = Buffer.from(glb as ArrayBuffer);
if (data.toString("ascii", 0, 4) !== "glTF" || data.readUInt32LE(8) !== data.length) throw Error("Invalid GLB");
const path=join(process.env.ANIMAKER_PILOT_BUILD_DIR||"dist",fixed?"anime-pilot-fixed.glb":portable?"anime-pilot-portable.glb":"anime-pilot.glb");
await writeFile(path, data);
console.log(`${path}: ${data.length} bytes. Geometry, skin and clips; live ink is in the HTML viewer.`);
