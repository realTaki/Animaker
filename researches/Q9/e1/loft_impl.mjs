// Exact release-only optional backend, imported at runtime, never changes main three/r179.
import {Vector3} from './loft185/node_modules/three/build/three.module.js';
import {LoftGeometry} from './loft185/node_modules/three/examples/jsm/geometries/LoftGeometry.js';
export function nativeLoft(d,samples,around){
  const rev=d.indices[1]===around;
  const order=Array.from({length:around},(_,j)=>rev?(around-j)%around:j);
  const rows=Array.from({length:samples+1},(_,i)=>order.map(j=>new Vector3(...d.vertices[i*around+j])));
  const g=new LoftGeometry(rows,{closed:true,capStart:true,capEnd:true});
  const p=g.getAttribute('position'),uv=g.getAttribute('uv'),index=g.index;
  if(!p||!uv||!index)throw Error('Native LoftGeometry returned no mesh');
  const station=Array.from({length:p.count},(_,k)=>k<(samples+1)*(around+1)?Math.floor(k/(around+1))/samples:k<(samples+1)*(around+1)+around?0:1);
  const out={vertices:Array.from({length:p.count},(_,i)=>[p.getX(i),p.getY(i),p.getZ(i)]),indices:Array.from(index.array),uv:Array.from(uv.array),station,order,kind:'native-loft185'};
  g.dispose();return out;
}
