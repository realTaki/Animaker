import type {BufferGeometry} from 'three';
/** Rebind the LOWER edge of a stationary upper-ink ribbon to the corresponding
 * physical leading lid rim. All lengths use the owner geometry's rest units. The rest target is
 * changed as a smooth section warp; completed closure is not overwritten. */
export function alignBrushToMargin(pen:BufferGeometry,lid:BufferGeometry,options:{
 horizontal:0|1|2;vertical:0|1|2;horizontalSign:1|-1;rim:readonly number[];
 maximumPull:number;underlap:number;upperFollow:number;fade:readonly [number,number,number,number];stations:number;
}){
 const p=pen.getAttribute('position'),cap=lid.getAttribute('position'),s=options,du=s.horizontal,dv=s.vertical;
 if(!p||!cap||p.itemSize!==3||cap.itemSize!==3||du===dv||![0,1,2].includes(du)||![0,1,2].includes(dv)
    ||![1,-1].includes(s.horizontalSign)||![s.maximumPull,s.underlap,s.upperFollow,...s.fade].every(Number.isFinite)
    ||s.maximumPull<=0||s.underlap<0||s.underlap>s.maximumPull||s.upperFollow<0||s.upperFollow>1
    ||s.fade[0]<0||s.fade[3]>1||!s.fade.every((n,i)=>!i||s.fade[i-1]<n)
    ||!Number.isInteger(s.stations)||s.stations<2||s.stations>2048
    ||s.rim.length<2||s.rim.some(i=>!Number.isInteger(i)||i<0||i>=cap.count))throw Error('Invalid brush / leading rim binding');
 const X=(k:number)=>s.horizontalSign*p.getComponent(k,du),Y=(k:number)=>p.getComponent(k,dv);
 const rim=s.rim.map(k=>[s.horizontalSign*cap.getComponent(k,du),cap.getComponent(k,dv)]).sort((a,b)=>a[0]-b[0]);
 if(!rim.every((p,i)=>p.every(Number.isFinite)&&(!i||p[0]>rim[i-1][0])))throw Error('Expected a single-valued carrier margin');
 const lo=rim[0][0],hi=rim.at(-1)![0],w=hi-lo,N=s.stations,ind=pen.index,triN=(ind?.count??p.count)/3;
 const samples:number[][]=[];
 const smooth=(a:number,b:number,x:number)=>{let t=Math.max(0,Math.min(1,(x-a)/(b-a)));return t*t*(3-2*t);};
 function at(x:number){const i=Math.max(1,rim.findIndex(q=>q[0]>x));const j=x>=hi?rim.length-1:i; const a=rim[j-1],b=rim[j],t=Math.max(0,Math.min(1,(x-a[0])/(b[0]-a[0])));return a[1]+(b[1]-a[1])*t;}
 for(let k=0;k<=N;k++){const x=lo+(hi-lo)*k/N,hits:number[]=[];
  for(let j=0;j<triN;j++){for(let n=0;n<3;n++){const a=ind?ind.getX(3*j+n):3*j+n,b=ind?ind.getX(3*j+(n+1)%3):3*j+(n+1)%3,ax=X(a),bx=X(b);
    if(x<Math.min(ax,bx)||x>Math.max(ax,bx)||Math.abs(ax-bx)<w*1.e-12)continue;
    hits.push(Y(a)+(Y(b)-Y(a))*(x-ax)/(bx-ax));}}
  if(!hits.length)throw Error('Pen does not span the measured upper tarsal rim');
  samples.push([Math.min(...hits),Math.max(...hits),at(x)]);
 }
 for(let i=0;i<p.count;i++){const t=(X(i)-lo)/w;if(t<=0||t>=1)continue;const u=t*N,j=Math.floor(u),f=u-j;
  const [bot,top,ey]=samples[j].map((a,k)=>a+(samples[j+1][k]-a)*f);
  const band=smooth(s.fade[0],s.fade[1],t)*(1-smooth(s.fade[2],s.fade[3],t));
  const delta=Math.min(0,Math.max(-s.maximumPull,ey-s.underlap-bot))*band;
  const lane=smooth(bot,Math.max(bot+w*1.e-6,top),Y(i));
  // Preserve the thickness of the outer nib, but keep the upper silhouette
  // mostly authored; the source thickens its brush toward the temple.
  p.setComponent(i,dv,Y(i)+delta*(1-(1-s.upperFollow)*lane));
 }
 p.needsUpdate=true;pen.computeVertexNormals();pen.computeBoundingSphere();

}
