// Renderer-agnostic asset boundary: topology and character vertex data are
// separate. A hand-authored or sculpted list can replace positions without
// needing an inverse mapping to a procedural seed. This is an indexed grid
// example; production topology should use semantic eye/mouth/ear edge loops.
import * as T from 'three';
export function separateIndexedSurface(mesh){
 const g=mesh.geometry,idx=g.index,uv=g.getAttribute('uv'),pos=g.getAttribute('position');
 if(!idx||!uv||!pos||pos.count!==uv.count)throw new Error('Expected indexed UV surface');
 return {topology:{version:1,vertexCount:pos.count,indices:Array.from(idx.array),uv:Array.from(uv.array)},
   positions:Array.from(pos.array)};
}
export function geometryFromVertices(topology,positions){
 if(positions.length!==3*topology.vertexCount||!positions.every(Number.isFinite)||topology.uv.length!==2*topology.vertexCount)throw new Error('Vertex slot mismatch');
 const g=new T.BufferGeometry();
 g.setAttribute('position',new T.Float32BufferAttribute(positions,3));
 g.setAttribute('uv',new T.Float32BufferAttribute(topology.uv,2));g.setIndex(topology.indices);g.computeVertexNormals();g.computeBoundingSphere();return g;
}
