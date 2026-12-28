/** Validate a painted cut-out before triangulation. A crossing nose-side
 * eyelash may still appear to work in Earcut; its generated triangles and
 * blink stroke weight are not an unambiguous filled brush. Coordinates may
 * be drawing millimetres or normalised local chart coordinates. */
export function assertSimpleBrush(poly:readonly (readonly number[])[]):void{
 if(poly.length<3||poly.some(p=>p.length!==2||p.some(n=>!Number.isFinite(n))))throw Error('Invalid brush polygon coordinates');
 const xs=poly.map(p=>p[0]),ys=poly.map(p=>p[1]),scale=Math.max(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys));if(!(scale>0))throw Error('Zero-sized brush polygon');
 const p=poly.map(q=>[(q[0]-xs[0])/scale,(q[1]-ys[0])/scale]);const cross=(a:number[],b:number[],c:number[])=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
 const near=1e-10,between=(a:number[],b:number[],c:number[])=>Math.abs(cross(a,b,c))<=near&&c.every((v,i)=>v>=Math.min(a[i],b[i])-near&&v<=Math.max(a[i],b[i])+near);let area=0;
 for(let i=0;i<p.length;i++){const a=p[i],b=p[(i+1)%p.length];if(Math.hypot(a[0]-b[0],a[1]-b[1])<near)throw Error('Collapsed brush edge');area+=a[0]*b[1]-a[1]*b[0];
  for(let j=i+2;j<p.length;j++){if(!i&&j===p.length-1)continue;const c=p[j],d=p[(j+1)%p.length],ca=cross(a,b,c),cb=cross(a,b,d),cc=cross(c,d,a),cd=cross(c,d,b);
   if((ca*cb<0&&cc*cd<0)||between(a,b,c)||between(a,b,d)||between(c,d,a)||between(c,d,b))throw Error('Self-intersecting brush polygon at edges '+i+' and '+j);}
 }if(Math.abs(area)<near)throw Error('Zero-area brush polygon');
}
