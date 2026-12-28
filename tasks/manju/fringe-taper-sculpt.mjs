// Experimental R76 physical width taper for the visibly bulbous lower
// splayed fringe. Keep the actual 3D centerline, minor cross-section axis,
// root and tip, and all topology; smoothly remove a secondary width bulge.
// One fixed object-space operation, not a camera-dependent outline.
export function refineFringeTaper(d,name,mode){
 if(!['linear','strong','shifted'].includes(mode))throw Error('Unknown fringe taper candidate');
 if(name!=='splayed far fringe')return d.vertices;
 const V=d.vertices,N=d.around;if(N!==12||V.length!==446)throw Error('Unexpected fixed R75 splayed topology');
 const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),sub=(a,b)=>a.map((x,i)=>x-b[i]),norm=q=>Math.sqrt(dot(q,q));
 function section(j){const P=V.slice(j*N,(j+1)*N).map(p=>p.map(Math.fround)),c=P.reduce((a,p)=>a.map((x,k)=>x+p[k]/N),[0,0,0]),X=P.map(p=>sub(p,c));
  let u=X.reduce((a,b)=>norm(b)>norm(a)?b:a),len=norm(u);if(!len)throw Error('Degenerate major axis');u=u.map(x=>x/len);
  for(let h=0;h<16;h++){const q=X.reduce((a,v)=>a.map((x,k)=>x+dot(v,u)*v[k]),[0,0,0]);len=norm(q);u=q.map(x=>x/len)}
  const s=Math.sqrt(X.reduce((a,v)=>a+dot(v,u)**2,0));return {P,c,u,s};
 }
 const s0=section(29).s,exponent=mode==='strong'?1.25:1,out=V.slice();
 for(let j=30;j<36;j++){const {P,c,u,s}=section(j),ratio=s0*((36-j)/7)**exponent/s;for(let k=0;k<N;k++){const amp=dot(sub(P[k],c),u);out[j*N+k]=P[k].map((x,a)=>Math.fround(x+(ratio-1)*amp*u[a]));}}
 // Single measured fixed centerline direction, fitted on six actual
 // visible strand IDs only. This shifts the lower sections rigidly, while
 // the validated taper shape/section thickness and upper root stay fixed.
 if(mode==='shifted'){
  const d=[-.030,-.013,.030];
  for(let j=29;j<37;j++){let t=(j-28)/8;t=t*t*(3-2*t);for(let k=0;k<N;k++){const i=j*N+k;out[i]=out[i].map((x,a)=>Math.fround(Math.fround(x)+d[a]*t));}}
  out[out.length-1]=out.at(-1).map((x,a)=>Math.fround(Math.fround(x)+d[a]));
 }
 return out;
}
