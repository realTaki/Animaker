import {Bone,Object3D,SkinnedMesh} from "three";
/** Positions in a skinned surface's author coordinates must use its inverse
 * bind, not attach() at the current scaled or animated pose. */
export function bindRigidPart(part:Object3D,mesh:SkinnedMesh,joint:Bone){
 const i=mesh.skeleton.bones.indexOf(joint);if(i<0)throw Error("Joint is not bound to this surface");
 joint.add(part);const bind=mesh.skeleton.boneInverses[i].clone().multiply(mesh.bindMatrix);bind.decompose(part.position,part.quaternion,part.scale);
 return part;
}
