/** Parameterize existing indexed swept ribbons. No model, lighting, camera,
 * renderer, vertex reordering or face splitting. The columns attribute is an
 * intrinsic value shared along the length of each strip. rootHint chooses
 * which of each chain's two actual ends is the root. Reversed winding is OK.
 * If a flat material is declared, all of its faces sample the same swatch. */
export type RibbonTile={vertices:number[],triangles:number[],width:number,height:number,solid:boolean,origin:[number,number]};
export type RibbonAtlasOptions={size:number,padding:number,solid:(indices:number[])=>boolean,sizeFor:(indices:number[])=>[number,number]};
export function ribbonAtlas(faces:ArrayLike<number>,column:ArrayLike<number>,rootHint:ArrayLike<number>,opt:RibbonAtlasOptions){
 const n=column.length;if(n!==rootHint.length||!n||!faces.length||faces.length%3)throw Error("Invalid ribbon vertices/triangles");
 const {size,padding:g}=opt;if(!Number.isInteger(size)||!Number.isInteger(g)||g<1||size<2*g+4)throw Error("Invalid atlas bounds");
 const adj=Array.from({length:n},()=>new Set<number>()),byFace=Array.from({length:n},()=>[] as number[]);
 for(let i=0;i<faces.length;i+=3){let k=[faces[i],faces[i+1],faces[i+2]];if(k.some(v=>!Number.isInteger(v)||v<0||v>=n)||new Set(k).size!==3)throw Error("Invalid triangle indices");byFace[k[0]].push(i/3);
  for(let a=0;a<3;a++){let v=k[a],w=k[(a+1)%3];adj[v].add(w);adj[w].add(v);}}
 const seen=new Uint8Array(n),uv=new Float32Array(n*2),tiles:RibbonTile[]=[];
 for(let start=0;start<n;start++)if(!seen[start]){
  const vs=[start],ts:number[]=[];seen[start]=1;
  for(let k=0;k<vs.length;k++){const v=vs[k];ts.push(...byFace[v]);for(const w of adj[v])if(!seen[w]){seen[w]=1;vs.push(w);}}
  if(!ts.length)throw Error("Unused vertex in ribbon mesh");vs.sort((a,b)=>a-b);const solid=opt.solid(vs),[width,height]=solid?[4,4]:opt.sizeFor(vs);
  if(![width,height].every(i=>Number.isInteger(i)&&i>=2&&i<=size-2*g))throw Error("Invalid requested tile extent");
  const tile:RibbonTile={vertices:vs,triangles:ts,width,height,solid,origin:[0,0]};tiles.push(tile);
  if(solid){for(const v of vs)uv.set([.5,.5],2*v);continue;}
  const cols=new Map<number,number[]>();for(const v of vs){const x=column[v];if(!Number.isFinite(x)||!Number.isFinite(rootHint[v]))throw Error("Nonfinite ribbon");const a=cols.get(x)??[];a.push(v);cols.set(x,a);}
  const keys=[...cols.keys()].sort((a,b)=>a-b),rows=cols.get(keys[0])!.length;
  const grid=new Map<number,[number,number]>(),cells=new Map<number,number[]>();
  if(keys.length<2||rows<2)throw Error("Cannot unwrap a non-ribbon component");
  for(const [ci,x] of keys.entries()){const chain=cols.get(x)!;if(chain.length!==rows)throw Error("Nonrectangular ribbon");
   const next=(v:number)=>[...adj[v]].filter(w=>column[w]===x);
   const ends=chain.filter(v=>next(v).length===1);if(ends.length!==2||chain.some(v=>next(v).length>2)||rootHint[ends[0]]===rootHint[ends[1]])throw Error("Ambiguous ribbon column");
   let v=rootHint[ends[0]]>rootHint[ends[1]]?ends[0]:ends[1],last=-1;
   for(let j=0;j<rows;j++){grid.set(v,[ci,j]);uv.set([(x-keys[0])/(keys[keys.length-1]-keys[0]),j/(rows-1)],v*2);
    const w=next(v).find(k=>k!==last);if(j===rows-1){if(w!==undefined)throw Error("Cyclic ribbon column");}else{if(w===undefined)throw Error("Broken ribbon column");last=v;v=w;}}
  }
  let winding=0;
  for(const t of ts){
   // Enforce a genuine two-triangle quad lattice; matching winding alone
   // cannot detect duplicated, crossing or missing coverage.
   const q=[faces[t*3],faces[t*3+1],faces[t*3+2]].map(i=>grid.get(i)!);
   const x=Math.min(...q.map(p=>p[0])),y=Math.min(...q.map(p=>p[1]));
   if(Math.max(...q.map(p=>p[0]))!==x+1||Math.max(...q.map(p=>p[1]))!==y+1)throw Error("Nonadjacent ribbon grid cell");
   const id=y*(keys.length-1)+x,ms=cells.get(id)??[];
   ms.push(q.reduce((mask,p)=>mask|(1<<((p[1]-y)*2+p[0]-x)),0));cells.set(id,ms);
   const [a,b,c]=[faces[t*3],faces[t*3+1],faces[t*3+2]].map(i=>uv.subarray(i*2,i*2+2));
   const area=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
   if(Math.abs(area)<1e-9)throw Error("Collapsed texture triangle");
   if(winding!==0&&Math.sign(area)!==winding)throw Error("Folded texture chart");winding=Math.sign(area);}
  if(cells.size!==(keys.length-1)*(rows-1))throw Error("Missing ribbon grid cell");
  for(const ms of cells.values())if(ms.length!==2||(ms[0]|ms[1])!==15||![6,9].includes(ms[0]&ms[1]))throw Error("Duplicate or overlapping ribbon grid cell");
 }
 const order=[...tiles].sort((a,b)=>b.height-a.height||b.width-a.width||a.vertices[0]-b.vertices[0]);let x=0,y=0,shelf=0;
 for(const t of order){const w=t.width+2*g,h=t.height+2*g;if(x+w>size){y+=shelf;x=0;shelf=0;}if(y+h>size)throw Error("Atlas is too small for requested sampling rate");
  t.origin=[x+g,y+g];for(const v of t.vertices){const q=2*v;uv[q]=(t.origin[0]+.5+uv[q]*(t.width-1))/size;uv[q+1]=(t.origin[1]+.5+uv[q+1]*(t.height-1))/size;}
  x+=w;shelf=Math.max(shelf,h);}
 return {uv,tiles,size,padding:g};
}
