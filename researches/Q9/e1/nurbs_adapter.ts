import * as T from 'three';
import {NURBSSurface} from 'three/addons/curves/NURBSSurface.js';
const s2=Math.SQRT1_2;
function clampedKnots(n:number,p:number){
 return [...Array(p+1).fill(0),...Array.from({length:n-p-1},(_,i)=>(i+1)/(n-p)),...Array(p+1).fill(1)];
}
const knotV=[0,0,0,.25,.25,.5,.5,.75,.75,1,1,1];
function exactAngleParam(j:number,around:number){
 const a=4*j/around,k=Math.floor(a),theta=(a-k)*Math.PI/2;let l=0,h=1;
 for(let i=0;i<36;i++){const t=(l+h)/2,u=1-t;const cur=Math.atan2(2*u*t*s2+t*t,u*u+2*u*t*s2);if(cur<theta)l=t;else h=t;}
 return (k+(l+h)/2)/4;
}
export function nurbsFromActualSections(d:any,n:number,samples:number,around:number){
 const deg=Math.min(3,n-1),ku=clampedKnots(n,deg),quadrant=[[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1],[1,0]];
 const rowIndex=Array.from({length:n},(_,i)=>Math.round(i*samples/(n-1)));
 if(new Set(rowIndex).size!==n)throw Error('Repeated control row');
 const cp=rowIndex.map(i=>{const s=d.sections[i],c=new T.Vector3(...s.center),x=new T.Vector3(...s.side),y=new T.Vector3(...s.normal);return quadrant.map(([a,b],j)=>{const p=c.clone().addScaledVector(x,s.halfWidth*a).addScaledVector(y,s.halfThickness*b);return new T.Vector4(p.x,p.y,p.z,j%2?s2:1);});});
 const surface=new NURBSSurface(deg,2,ku,knotV,cp),vts=[],pt=new T.Vector3(),params=Array.from({length:around},(_,j)=>exactAngleParam(j,around));
 for(let i=0;i<=samples;i++)for(let j=0;j<around;j++){
  if(i===0||i===samples)vts.push(d.vertices[i*around+j].slice());
  else {surface.getPoint(i/samples,params[j],pt);vts.push(pt.toArray());}
 }
 vts.push(d.vertices.at(-2).slice(),d.vertices.at(-1).slice());
 return {vertices:vts,indices:d.indices.slice(),uv:d.uv.slice(),station:Array.from({length:vts.length},(_,k)=>k<(samples+1)*around?Math.floor(k/around)/samples:k===(samples+1)*around?0:1),rowIndex,derivedControlPoints:n*9,order:Array.from({length:around},(_,j)=>j),kind:'r179-nurbs'};
}
