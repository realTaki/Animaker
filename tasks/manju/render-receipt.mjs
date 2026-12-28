// Character adapter only: the shared receipt is deliberately traversal-free.
// Preserve the original neutral stream order: semantic head, then actual
// authoring hair records in their stable order, never skinned/posed data.
import {geometryReceipt} from '../../base/qa/geometry-receipt.mjs';
export function renderGeometryReceipt(head,records){
 return geometryReceipt([{name:'HEAD',mesh:head},...records].map(({name,mesh})=>({
  name,positions:mesh.geometry.attributes.position.array,indices:mesh.geometry.index.array
 })));
}
