/** Fixed, count-preserving rest-relative PBD-like pose projection.
 * All arrays use world metres; relative residuals are head-frame vectors.
 * Original native pose is the target, not an input from held intersections. */
export function clip01(x){return Math.max(0,Math.min(1,x))}
export function segpoint(p,a,b,q){
 const x=p[b]-p[a],y=p[b+1]-p[a+1],z=p[b+2]-p[a+2],wx=q[0]-p[a],wy=q[1]-p[a+1],wz=q[2]-p[a+2];
 const t=clip01((x*wx+y*wy+z*wz)/Math.max(1e-20,x*x+y*y+z*z));
 const dx=p[a]+t*x-q[0],dy=p[a+1]+t*y-q[1],dz=p[a+2]+t*z-q[2];return [t,dx,dy,dz,Math.hypot(dx,dy,dz)];
}
export function segseg(p,i,j,k,l){
 const u0=p[j]-p[i],u1=p[j+1]-p[i+1],u2=p[j+2]-p[i+2],v0=p[l]-p[k],v1=p[l+1]-p[k+1],v2=p[l+2]-p[k+2],w0=p[i]-p[k],w1=p[i+1]-p[k+1],w2=p[i+2]-p[k+2];
 const a=u0*u0+u1*u1+u2*u2,e=v0*v0+v1*v1+v2*v2,b=u0*v0+u1*v1+u2*v2,c=u0*w0+u1*w1+u2*w2,f=v0*w0+v1*w1+v2*w2,den=a*e-b*b;
 let s=den>1e-20?clip01((b*f-c*e)/den):0,t=(b*s+f)/Math.max(e,1e-20);
 if(t<0){t=0;s=clip01(-c/Math.max(a,1e-20));}else if(t>1){t=1;s=clip01((b-c)/Math.max(a,1e-20));}
 const dx=w0+u0*s-v0*t,dy=w1+u1*s-v1*t,dz=w2+u2*s-v2*t;return [s,t,dx,dy,dz,Math.hypot(dx,dy,dz)];
}
const mass=i=>(i/3)%5===0?0:1;
export function makePacket(rest,radii,points,config,front){
 let pairs=[],garments=[];
 for(let a=0;a<17;a++)for(let b=a+1;b<17;b++)for(let u=0;u<4;u++)for(let v=0;v<4;v++){
  const i=15*a+3*u,j=i+3,k=15*b+3*v,l=k+3;
  const d=segseg(rest,i,j,k,l)[5],r=radii[a*4+u]+radii[b*4+v];
  pairs.push([i,j,k,l,Math.max(0,Math.min(d,r)-config.projection.gap_slack_m)]);
 }
 for(let a=0;a<17;a++)for(let u=0;u<4;u++){
  const i=15*a+3*u,j=i+3,r=radii[a*4+u]+config.proxy.radius_m;
  for(let k=0;k<points.length;k++){const d=segpoint(rest,i,j,points[k])[4];
   if(d<=r+config.proxy.neighbor_rest_extra_m)garments.push([i,j,k,Math.max(0,Math.min(d,r)-config.projection.gap_slack_m)]);
  }
 }
 let len=[],caps=[];for(let a=0;a<17;a++){caps.push((front[a]?config.projection.front_max_deg:config.projection.rear_max_deg)*Math.PI/180);for(let u=0;u<4;u++){const i=15*a+3*u;len.push(Math.hypot(rest[i+3]-rest[i],rest[i+4]-rest[i+1],rest[i+5]-rest[i+2]));}}
 return {pairs,garments,len,caps};
}
function add(p,i,w,x,y,z){p[i]+=w*x;p[i+1]+=w*y;p[i+2]+=w*z}
export function applyProjection(a,initial,packet,cloth,sweeps){
 const p=Float64Array.from(initial);let active=0,maxPen=0;
 function lengths(){
  for(let c=0;c<17;c++){const r=15*c; p.set(a.subarray(r,r+3),r);
   for(let k=0;k<4;k++){const i=r+3*k,j=i+3,ax=a[j]-a[i],ay=a[j+1]-a[i+1],az=a[j+2]-a[i+2],an=Math.hypot(ax,ay,az);
    let vx=p[j]-p[i],vy=p[j+1]-p[i+1],vz=p[j+2]-p[i+2],vn=Math.hypot(vx,vy,vz);let x=ax/an,y=ay/an,z=az/an;
    if(vn>1e-12){vx/=vn;vy/=vn;vz/=vn;const dot=Math.max(-1,Math.min(1,vx*x+vy*y+vz*z)),cap=packet.caps[c];
     if(dot>=Math.cos(cap)){x=vx;y=vy;z=vz;}else{let px=vx-dot*x,py=vy-dot*y,pz=vz-dot*z,nn=Math.hypot(px,py,pz);if(nn>1e-12){x=x*Math.cos(cap)+px/nn*Math.sin(cap);y=y*Math.cos(cap)+py/nn*Math.sin(cap);z=z*Math.cos(cap)+pz/nn*Math.sin(cap);}}
    }
    const L=packet.len[c*4+k];p[j]=p[i]+x*L;p[j+1]=p[i+1]+y*L;p[j+2]=p[i+2]+z*L;
   }
  }
 }
 lengths();
 for(let sweep=0;sweep<sweeps;sweep++){
  for(const [i,j,k,l,min]of packet.pairs){
   const [s,t,dx,dy,dz,d]=segseg(p,i,j,k,l);if(d>=min||d<1e-12)continue;
   const wi=mass(i)*(1-s),wj=mass(j)*s,wk=mass(k)*(1-t),wl=mass(l)*t;
   const den=wi*(1-s)+wj*s+wk*(1-t)+wl*t;if(den<1e-12)continue;
   const pen=min-d,q=pen/(den*d);active++;maxPen=Math.max(maxPen,pen);
   add(p,i,wi*q,dx,dy,dz);add(p,j,wj*q,dx,dy,dz);add(p,k,-wk*q,dx,dy,dz);add(p,l,-wl*q,dx,dy,dz);
  }
  for(const [i,j,k,min]of packet.garments){
   const [s,dx,dy,dz,d]=segpoint(p,i,j,cloth[k]);if(d>=min||d<1e-12)continue;
   const wi=mass(i)*(1-s),wj=mass(j)*s,den=wi*(1-s)+wj*s;if(den<1e-12)continue;
   const pen=min-d,q=pen/(den*d);active++;maxPen=Math.max(maxPen,pen);add(p,i,wi*q,dx,dy,dz);add(p,j,wj*q,dx,dy,dz);
  }
  lengths();
 }
 return {p,active,maxPen};
}
