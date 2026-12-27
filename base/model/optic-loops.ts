import {BufferGeometry,Float32BufferAttribute} from 'three';
/** Explicit, editable optical disk. The stable IDs are centre=0, followed
 * by concentric rings (j,sector). The outer edge is the authored lid contour,
 * not an oval stamp. Entire surface is a height graph over frontal XY: depth
 * control edits cannot make a front triangle turn inside out. */
export type OpticLoops={depthMm:number[][];rings:number;sectors:number;irisAnchorX:number;rimBlend:number;profileClearanceMm:number};
export function depthBrush(keys:number[][]){
 const ny=keys.length,nx=keys[0]?.length??0;if(ny<4||nx<4||keys.some(r=>r.length!==nx||r.some(v=>!Number.isFinite(v))))throw Error('Invalid optic controls');
 const bases=(t:number,N:number)=>{t=Math.max(0,Math.min(1,t))*(N-1);const i=Math.floor(t),a=t-i,b=1-a;return {i:[i-1,i,i+1,i+2].map(k=>Math.max(0,Math.min(N-1,k))),w:[b*b*b/6,(3*a*a*a-6*a*a+4)/6,(-3*a*a*a+3*a*a+3*a+1)/6,a*a*a/6]};};
 return (t:number,v:number)=>{const x=bases(t,nx),y=bases(v,ny);let a=0;for(let j=0;j<4;j++)for(let i=0;i<4;i++)a+=keys[y.i[j]][x.i[i]]*y.w[j]*x.w[i];return a*.001;};
}
type XY=[number,number];
export function opticDisk(side:number,nr:number,ns:number,center:XY,boundary:(s:number)=>XY,depth:(x:number,y:number)=>number,uv:(x:number,y:number)=>XY,back=false){
 if(!Number.isInteger(nr)||!Number.isInteger(ns)||nr<3||ns<16||(side!==-1&&side!==1))throw Error('Invalid closed optical layout');
 const pos:number[]=[],tex:number[]=[],idx:number[]=[],g=new BufferGeometry();
 function push(x:number,y:number){pos.push(side*x,y,depth(x,y));tex.push(...uv(x,y));}
 push(...center);const ix=(r:number,j:number)=>r===0?0:1+(r-1)*ns+(j+ns)%ns;
 for(let i=1;i<=nr;i++)for(let j=0;j<ns;j++){const b=boundary(j/ns),q=i/nr,x=center[0]+q*(b[0]-center[0]),y=center[1]+q*(b[1]-center[1]);push(x,y);
 const a=ix(i-1,j),c=ix(i,j),d=ix(i,j+1);if(i===1)idx.push(a,c,d);else idx.push(a,c,d,a,d,ix(i-1,j+1));}
 // Boundary starts at nasal corner and follows the upper lid to temporal.
 // That traversal is clockwise in undistorted +X,+Y projection.
 if((side===1)!==back)for(let j=0;j<idx.length;j+=3)[idx[j+1],idx[j+2]]=[idx[j+2],idx[j+1]];
 g.setAttribute('position',new Float32BufferAttribute(pos,3));g.setAttribute('uv',new Float32BufferAttribute(tex,2));g.setIndex(idx);g.computeVertexNormals();return g;
}
