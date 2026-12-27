import { Color, Mesh, Object3D, Quaternion, Vector3, SkinnedMesh, SRGBColorSpace, ShaderMaterial, Texture } from "three";
import { assets } from "clay";
import { Face } from "./face";
import { PAINT as COAT } from "./paint/coat";
import { BEND, PAINT as HAIR } from "./paint/hair";
import { PAINT as LEGS } from "./paint/legs";
import { PAINT as TORSO } from "./paint/torso";
import { Paint, makeDrawingMaterials,pilotDrawing,type DrawingInputs } from "./toon";

function sheet(t: Texture): Texture { t.colorSpace = SRGBColorSpace; t.anisotropy = 8; return t; }

/** Paints a freshly loaded model of her, which must still stand as it was built. Returns her face, to be updated once a frame, her meshes, `shine`, which gives all of her a light of her own, and `gear`, the paint of her belt and pistol. */
export type HeadParts={head:Object3D,face:Mesh,hair:Mesh,undercoat?:Mesh,frame:{metresPerUnit:number,centre:Vector3,axes:Quaternion},drawingAttribute:string};
/** Rebind rig and mesh names without assuming that ordinary [0,1] material
 * texture coordinates contain a mm position on the front drawing. */
export function paintPilot(model:Object3D, binding?:HeadParts, profile:DrawingInputs=pilotDrawing){
    const parts=binding??{head:model.getObjectByName('Head')!,face:model.getObjectByName('Face') as Mesh,hair:model.getObjectByName('Hair') as Mesh,undercoat:model.getObjectByName('Temporal roots') as Mesh,frame:{metresPerUnit:.001,centre:new Vector3(),axes:new Quaternion()},drawingAttribute:'uv'};
    if(!parts.head||!parts.face?.isMesh||!parts.hair?.isMesh||!(parts.frame.metresPerUnit>0))throw Error("Incomplete drawable head binding");
    const drawing=parts.face.geometry.getAttribute(parts.drawingAttribute);
    if(!drawing || drawing.itemSize!==2)throw Error("Expected an authored 2D face drawing attribute in character units");
    if(parts.drawingAttribute!=='uv'){const geometry=parts.face.geometry.clone();geometry.setAttribute('uv',drawing.clone());parts.face.geometry=geometry;}
    const found:Mesh[]=[],face=new Face(parts.head,model,parts.frame);
    const brushes=makeDrawingMaterials(face,profile),{toon,toonFace,dress}=brushes,skin=toonFace(face);
    face.onYaw=brushes.setYaw;
    let faceOutline:Mesh|undefined,hairOutline:Mesh|undefined,undercoatOutline:Mesh|undefined;
    // Each part's sheet of prints. A part that has none uses clear.png.
    const torso = toon(TORSO, sheet(assets.texture("reference/pilot/texture/clear.png"))), legs = toon(LEGS, sheet(assets.texture("reference/pilot/texture/legs.png")));
    const coat = toon(COAT, sheet(assets.texture("reference/pilot/texture/coat.png"))), hair = toon(HAIR, sheet(assets.texture("reference/pilot/texture/clear.png")), BEND);
    model.traverse((o: Object3D): void => { if (o instanceof Mesh) { found.push(o); } });
    for (const m of found) {
        m.frustumCulled = false;
        if (m === parts.face) { faceOutline=dress(m, skin,"face"); } else if(m===parts.undercoat){undercoatOutline=dress(m,skin,"face");}else { const hull=dress(m, m.name === "Torso" ? torso : m.name === "Legs" || m.name === "Pistol" ? legs : m.name === "Coat" ? coat : hair,m===parts.hair?"hair":"other");if(m===parts.hair)hairOutline=hull; }
    }
    const shine = (light: Color): void => { skin.uniforms.uAura.value.copy(light); for (const m of [torso, legs, coat, hair]) { m.uniforms.uAura.value.copy(light); } };
    return { face, meshes:found,shine,gear:legs,draw:brushes,parts,faceOutline:faceOutline!,hairOutline:hairOutline!,undercoatOutline };
}
