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
