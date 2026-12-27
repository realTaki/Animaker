import assert from 'node:assert/strict';
import {verifyRootExtension as verify,runRootExtensionFixture} from '../qa/check-root-extension.mjs';
import {makeLayeredHair} from '../../reference/manju/layered-hair.mjs';
runRootExtensionFixture();
const before=makeLayeredHair({extendRoots:false}),after=makeLayeredHair(),r=[];
for(const a of after.records){if(!a.data.rootExtendedRings)continue;const b=before.records.find(x=>x.name===a.name);assert(b);const v=verify(b.data,a.data),count=v.preservedBodyVertices,J=v.addedVertices;
 const oldColor=b.mesh.geometry.attributes.color.array,newColor=a.mesh.geometry.attributes.color.array;
 assert.deepEqual(newColor.slice(J*3,(J+count)*3),oldColor.slice(0,count*3));
 assert.deepEqual(newColor.slice(-3),oldColor.slice(-3));
 const oldMeshUV=b.mesh.geometry.attributes.uv.array,newMeshUV=a.mesh.geometry.attributes.uv.array;
 assert.deepEqual(newMeshUV.slice(J*2,(J+count)*2),oldMeshUV.slice(0,count*2));
 assert.deepEqual(newMeshUV.slice(-4),oldMeshUV.slice(-4));
 const name=a.name+' / surface-anchored ink',oldInk=before.root.getObjectByName(name),newInk=after.root.getObjectByName(name);
 assert(oldInk&&newInk);assert.deepEqual(newInk.geometry.attributes.position.array,oldInk.geometry.attributes.position.array);
 assert.deepEqual(newInk.geometry.index.array,oldInk.geometry.index.array);
 r.push({name:a.name,...v,preservedActualBodyColors:count+1,preservedMeshUVs:count+2,preservedInkVertices:oldInk.geometry.attributes.position.count})}
assert.equal(r.length,2);console.log({actualRole:r});
