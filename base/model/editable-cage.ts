import {BufferGeometry,Float32BufferAttribute} from 'three';
import {meshPatch,subdividePatch,type PatchPoint} from './subdivision-patch';
export interface EditableCage{vertices:number[][];faces:number[][];faceRegions?:string[];loops:Record<string,number[][]>}
export function evaluateCage(cage:EditableCage,level:number,edits:ReadonlyMap<number,readonly number[]>=new Map()){
 const vs=cage.vertices.map((p,i)=>{const d=edits.get(i);return (d?p.map((x,j)=>x+d[j]):p).slice() as PatchPoint;});
 for(const r of Object.values(cage.loops))for(const side of r)for(const i of side)if(!Number.isInteger(i)||i<0||i>=vs.length)throw Error('Unbound semantic loop');
 const q=subdividePatch({vertices:vs,faces:cage.faces,loops:cage.loops,regions:cage.faceRegions},level),s=meshPatch(q),g=new BufferGeometry();
 g.setAttribute('position',new Float32BufferAttribute(s.position,3));g.setAttribute('normal',new Float32BufferAttribute(s.normal,3));g.setIndex(s.index);g.computeBoundingSphere();
 return {geometry:g,quads:q.faces,vertices:q.vertices,realMeshEdgeLoops:q.loops,regions:q.regions};
}
