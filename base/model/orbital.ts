/**
 * A neutral orbital plane: rounds the side of a box-like stylized skull using
 * measured front-vs-side corner/iris depths. All distances use local metres.
 * Smooth support spreads across the cheek and temple; never evaluates a camera.
 */
export type OrbitalPlane={eyeY:number,verticalRadius:number,innerX:number,irisX:number,outerX:number,innerRetreat:number,irisRetreat:number,outerRetreat:number,depthJoin:[number,number],templeReturn?:number;templeSpan?:number};
export function orbitalPlane(s:OrbitalPlane){
 const smooth=(lo:number,hi:number,v:number)=>{let t=Math.min(1,Math.max(0,(v-lo)/(hi-lo)));return t*t*(3-2*t);};
 if(!(s.innerX>0 && s.irisX>s.innerX && s.outerX>s.irisX && s.verticalRadius>0 && s.depthJoin[1]>s.depthJoin[0]))throw Error('Invalid orbital plane measurements');
 // Smooth monotone Hermite interpolation. A broad lower shoulder continues
 // beyond the external canthus so the real lateral face can occlude the globe.
 const xs=[0,s.innerX,s.irisX,s.outerX,s.outerX*1.6],zs=[0,s.innerRetreat,s.irisRetreat,s.outerRetreat,s.outerRetreat],
 slopes=xs.map((_,i)=>i===0||i===xs.length-1?0:Math.max(0,Math.min((zs[i]-zs[i-1])/(xs[i]-xs[i-1]),(zs[i+1]-zs[i])/(xs[i+1]-xs[i]))));
 return function displacement(x:number,y:number,z:number){x=Math.abs(x);let i=0;while(i<xs.length-2&&x>xs[i+1])i++;const len=xs[i+1]-xs[i],t=Math.min(1,Math.max(0,(x-xs[i])/len)),u=1-t;
 const d=u*u*(1+2*t)*zs[i]+t*t*(3-2*t)*zs[i+1]+len*(t*u*u*slopes[i]-t*t*u*slopes[i+1]);const roll=s.templeReturn??0;const temple=1.-roll*smooth(s.outerX,s.outerX+(s.templeSpan??s.outerX*.22),x);return temple*d*Math.exp(-.5*((y-s.eyeY)/s.verticalRadius)**2)*smooth(s.depthJoin[0],s.depthJoin[1],z);};
}

/** Continuous neutral space *lateral* support around the outer canthus. Its
 * front/side projection has no sudden return in depth or folded side hull.
 * It is applied identically to skin and all registered optical vertices. */
export function lateralOrbit(s:{eyeY:number;lowerX:number;upperX:number;spread:number;vertical:number;depthCenter:number;depthRadius:number}){
 if(!(s.upperX>s.lowerX&&Math.abs(s.spread)<(s.upperX-s.lowerX)*.56&&s.vertical>0&&s.depthRadius>0))throw Error('Invalid temporal support');
 return (x:number,y:number,z:number)=>{const u=Math.max(0,Math.min(1,(Math.abs(x)-s.lowerX)/(s.upperX-s.lowerX))),dy=(y-s.eyeY)/s.vertical,dz=(z-s.depthCenter)/s.depthRadius;
 return x+Math.sign(x)*s.spread*u*u*(3-2*u)*Math.exp(-dy*dy-dz*dz);};
}
