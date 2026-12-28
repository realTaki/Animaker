/** Stationary, tapered cubic strokes in a feature's own surface chart.
 * Coordinates are not camera, screen, or object/world coordinates. */
export type CurveBrush={controls:number[][];radii:number[];strength:number;color:number[]};
export function chartStrokes(paths:CurveBrush[],steps=36){
 const segs=paths.flatMap(q=>{if(q.controls.length!==4||q.radii.length!==3)throw Error('Cubic chart stroke requires 4 points and 3 radii');const pts=Array.from({length:steps+1},(_,j)=>{
 const t=j/steps,z=1-t,w=[z*z*z,3*z*z*t,3*z*t*t,t*t*t];return [0,1].map(k=>w.reduce((a,f,i)=>a+q.controls[i][k]*f,0));});
 return pts.slice(1).map((b,j)=>{const a=pts[j],x=b[0]-a[0],y=b[1]-a[1],r=Math.max(...q.radii)*1.3;return {a,x,y,l2:x*x+y*y||1,t:j/steps,dt:1/steps,
 lo:[Math.min(a[0],b[0])-r,Math.min(a[1],b[1])-r],hi:[Math.max(a[0],b[0])+r,Math.max(a[1],b[1])+r],q};});});
 return (x:number,y:number)=>{let k=0,col=[1,1,1];for(const s of segs){if(x<s.lo[0]||x>s.hi[0]||y<s.lo[1]||y>s.hi[1])continue;
  const f=Math.max(0,Math.min(1,((x-s.a[0])*s.x+(y-s.a[1])*s.y)/s.l2)),t=s.t+f*s.dt,z=1-t,r=s.q.radii[0]*z*z+2*s.q.radii[1]*z*t+s.q.radii[2]*t*t;
  const d=Math.hypot(x-s.a[0]-f*s.x,y-s.a[1]-f*s.y);let w=Math.max(0,Math.min(1,(r-d)/.009+.5));w=w*w*(3-2*w)*s.q.strength;
  if(w>k){k=w;col=s.q.color;}}return col.map(c=>1-k*(1-c));};
}

export type CelRegion={boundary:number[][];color:number[];opacity:number;feather:number};
/** Fixed, closed quadratic pen regions. Each boundary point is a quadratic
 * control; neighbouring edge midpoints are joined, so the fill has a smooth
 * outline. Optional feather softens the edge without blurring the line art. */
export function chartPaint(paths:CurveBrush[],regions:CelRegion[]=[]){
 const ink=chartStrokes(paths);
 const fills=regions.map(a=>{const b=a.boundary,n=b.length;if(n<3||a.feather<=0||a.opacity<0||a.opacity>1)throw Error('Invalid cel region');
 const segs:number[][]=[];for(let i=0;i<n;i++){const p=b[(i+n-1)%n],q=b[i],r=b[(i+1)%n];for(let j=0;j<8;j++){const t=j/8,z=1-t;segs.push([0,1].map(k=>.5*z*z*(p[k]+q[k])+2*z*t*q[k]+.5*t*t*(q[k]+r[k])));}}
 const X=segs.map(v=>v[0]),Y=segs.map(v=>v[1]);return {a,segs,box:[Math.min(...X)-a.feather,Math.max(...X)+a.feather,Math.min(...Y)-a.feather,Math.max(...Y)+a.feather]};});
 return(x:number,y:number)=>{const rgb=ink(x,y);for(const {a,segs,box} of fills){
 if(x<box[0]||x>box[1]||y<box[2]||y>box[3])continue;
 let inside=false,dist=Infinity;
 for(let j=0;j<segs.length;j++){const p=segs[j],q=segs[(j+1)%segs.length],dx=q[0]-p[0],dy=q[1]-p[1],u=Math.min(1,Math.max(0,((x-p[0])*dx+(y-p[1])*dy)/(dx*dx+dy*dy||1)));dist=Math.min(dist,(x-p[0]-u*dx)**2+(y-p[1]-u*dy)**2);
 if((p[1]>y)!==(q[1]>y)&&x<p[0]+(y-p[1])*dx/dy)inside=!inside;}
 let t=Math.max(0,Math.min(1,.5+(inside?1:-1)*Math.sqrt(dist)/(2*a.feather)));t=t*t*(3-2*t)*a.opacity;
 for(let k=0;k<3;k++)rgb[k]*=1+t*(a.color[k]-1);}return rgb;};
}
