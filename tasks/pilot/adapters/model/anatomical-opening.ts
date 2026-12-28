import {BufferGeometry,BufferAttribute} from "three";
/** Replace the interior of an indexed triangular patch by a physical cavity.
 * The boundary is selected once on a semantic rest chart. Intersections are
 * shared along actual edges; each resulting loop carries an inward-facing
 * quad wall and a recessed floor. Unaffected original vertex IDs/attributes
 * and triangles are retained. This is a rest-mesh authoring operation, not a
 * camera effect or an alpha cutout. Designed for rigidly bound facial skin.
 * For mixed skinning on an edge supply a proper influences merger instead. */
export interface Opening {
 name:string;
 level:(g:BufferGeometry,i:number)=>number; // negative on the area to open
 layers:readonly {inset:number;depth:number}[]; // normalized radius, metres
 toward:(p:readonly number[],inset:number,depth:number)=>[number,number,number];
}
export function anatomicalOpening(source:BufferGeometry,spec:Opening):BufferGeometry {
 if(!source.index||source.groups.length>1||Object.keys(source.morphAttributes).length)throw Error("Bind a single indexed neutral patch before skin morphs/material groups");
 const g=source.clone();g.userData={...source.userData};const n=g.getAttribute("position").count,idx=g.index!,d=Array.from({length:n},(_,i)=>spec.level(g,i));
 const names=Object.keys(g.attributes);const data:Record<string,number[]>={},step:Record<string,number>={};
 for(const k of names){const a=g.getAttribute(k) as BufferAttribute;if(!a.array||a.normalized)throw Error("Expand packed or normalized attributes before authoring a patch");step[k]=a.itemSize;data[k]=Array.from(a.array);}
 if(!spec.layers.length||spec.layers.some((l,k)=>l.inset<=0||l.inset>=1||l.depth<=0||(k>0&&(l.inset<=spec.layers[k-1].inset||l.depth<=spec.layers[k-1].depth))))throw Error("Socket rings must recede monotonically");
 const ids:number[]=[],cached=new Map<string,number>(),edges:[number,number][]=[];let removed=0;
 const val=(k:string,i:number,c:number)=>data[k][i*step[k]+c];
 function append(a:number,b:number,t:number,p?:number[]){const out=data.position.length/3;
  for(const k of names)for(let c=0;c<step[k];c++){const A=val(k,a,c),B=val(k,b,c);
   if(k==="skinIndex"&&A!==B)throw Error("Opening crosses a skin-joint chart seam");
   data[k].push(k==="position"&&p?p[c]:A+t*(B-A));}
  return out;}
 function intersect(a:number,b:number){const key=a<b?a+":"+b:b+":"+a;let i=cached.get(key);
  if(i===undefined){const t=d[a]/(d[a]-d[b]);i=append(a,b,t);cached.set(key,i);}return i;}
 for(let k=0;k<idx.count;k+=3){const tri=[idx.getX(k),idx.getX(k+1),idx.getX(k+2)],outside=tri.filter(i=>d[i]>=0).length;
  if(outside===3){ids.push(...tri);continue;}removed++;if(!outside)continue;
  const out:number[]=[];for(let s=0;s<3;s++){const a=tri[s],b=tri[(s+1)%3];if(d[a]>=0)out.push(a);if((d[a]>=0)!==(d[b]>=0))out.push(intersect(a,b));}
  for(let t=1;t<out.length-1;t++)ids.push(out[0],out[t],out[t+1]);
  for(let i=0;i<out.length;i++){const a=out[i],b=out[(i+1)%out.length];if(a>=n&&b>=n)edges.push([b,a]);}
 }
 if(!removed||edges.length<6)throw Error("Opening missed the chart, or is below its source resolution: "+spec.name);
 const nx=new Map<number,number>();for(const [a,b] of edges){if(nx.has(a))throw Error("Nonmanifold opening");nx.set(a,b);}
 const order=[edges[0][0]];while(order.length<=edges.length){const last=nx.get(order.at(-1)!);if(last===undefined)throw Error("Open facial wall");if(last===order[0])break;order.push(last);}
 if(order.length!==edges.length||nx.get(order.at(-1)!)!==order[0])throw Error("Opening must have exactly one boundary loop");
 let ring=order;const semantic:number[][]=[ring];const position=(id:number)=>[val("position",id,0),val("position",id,1),val("position",id,2)];
 for(const layer of spec.layers){const next=order.map(i=>append(i,i,0,spec.toward(position(i),layer.inset,layer.depth)));
  for(let j=0;j<ring.length;j++){const k=(j+1)%ring.length;ids.push(ring[j],ring[k],next[k],ring[j],next[k],next[j]);}
  ring=next;semantic.push(ring);}
 const mean=ring.reduce((a,j)=>a.map((x,i)=>x+position(j)[i]/ring.length),[0,0,0]),center=append(ring[0],ring[0],0,mean);
 for(let j=0;j<ring.length;j++)ids.push(ring[j],ring[(j+1)%ring.length],center);
 for(const k of names){const a=g.getAttribute(k) as BufferAttribute;const Typed=a.array.constructor as new(v:ArrayLike<number>)=>typeof a.array;g.setAttribute(k,new BufferAttribute(new Typed(data[k]),a.itemSize,false));}
 g.setIndex(ids);g.computeVertexNormals();g.computeBoundingBox();g.computeBoundingSphere();
 const history=(g.userData.anatomicalOpenings??[]) as unknown[];g.userData.anatomicalOpenings=[...history,{name:spec.name,sourceVertexCount:n,removedTriangles:removed,rings:semantic,floor:center}];return g;
}
