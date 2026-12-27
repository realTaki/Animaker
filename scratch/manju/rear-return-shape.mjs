import edit from './rear-return-distal-edit.json' with {type:'json'};
import {fixedMeshFingerprint} from './front-lock-shape.mjs';
// The fixed posterior pink return is a directly authored role asset edit,
// not a second procedural generator. Only free rings 18..28 and the tip cap
// are editable in this frozen variant. All prior contact rings stay exact.
export function refineRearReturnShape(d,name){
 if(name!==edit.role)return d.vertices;
 const V=d.vertices;if(edit.schema!=='fixed-indexed-distal-vertex-edit-v1'||d.around!==12||d.stations!==28||V.length!==350||edit.firstUnchangedRings!==18||edit.changed.length!==133)throw Error('Unexpected rear return topology');
 if(fixedMeshFingerprint(V.flat(),'f32')!==edit.baselinePositionFNV64||fixedMeshFingerprint(d.indices,'u32')!==edit.baselineIndexFNV64)throw Error('Rear return edit requires frozen role P/I; re-audit changed baseline');
 let expected=216;const changes=new Map();for(const [i,p]of edit.changed){if(expected===348)expected=349;if(i!==expected++||p.length!==3||!p.every(Number.isFinite))throw Error('Invalid authored distal slot');changes.set(i,p)}
 return V.map((p,i)=>changes.get(i)?.slice()??p);
}
