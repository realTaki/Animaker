// Reattach mesh parts to a changed explicit skin via fixed anatomical-axis
// intersection. No camera or viewer state enters this calculation.
export function projectedSampler(geometry,axes=[0,1,2],direction=1,res=56){
 const p=geometry.attributes.position.array,ix=geometry.index.array,tri=[],bounds=[Infinity,Infinity,-Infinity,-Infinity];
 for(let i=0;i<p.length;i+=3){const x=p[i+axes[0]],y=p[i+axes[1]];bounds[0]=Math.min(bounds[0],x);bounds[1]=Math.min(bounds[1],y);bounds[2]=Math.max(bounds[2],x);bounds[3]=Math.max(bounds[3],y)}
 const bins=Array.from({length:res*res},()=>[]);
 const bx=x=>Math.max(0,Math.min(res-1,Math.floor((x-bounds[0])/(bounds[2]-bounds[0])*res)));
 const by=y=>Math.max(0,Math.min(res-1,Math.floor((y-bounds[1])/(bounds[3]-bounds[1])*res)));
 for(let j=0;j<ix.length;j+=3){const t=[0,1,2].map(k=>Array.from(axes,a=>p[3*ix[j+k]+a]));
  const [a,b,c]=t,den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);if(Math.abs(den)<1e-12)continue;
  const x0=bx(Math.min(...t.map(q=>q[0]))),x1=bx(Math.max(...t.map(q=>q[0]))),y0=by(Math.min(...t.map(q=>q[1]))),y1=by(Math.max(...t.map(q=>q[1])));
  const k=tri.length;tri.push([a,b,c,den]);for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++)bins[y*res+x].push(k)
 }
 return (x,y)=>{
  if(x<bounds[0]||x>bounds[2]||y<bounds[1]||y>bounds[3])return null;
  let best=null;
  for(const k of bins[by(y)*res+bx(x)]){
   const [a,b,c,d]=tri[k],w1=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/d,w2=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/d,w3=1-w1-w2;
   if(Math.min(w1,w2,w3)<-1e-6)continue;const z=w1*a[2]+w2*b[2]+w3*c[2];if(best===null||direction*z>direction*best)best=z;
  }return best;
 };
}
