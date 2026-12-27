/** Stationary pigment on the actual corneal chart (scleral coordinate measured
 * in iris radii). No view vector, camera frame, or 2D character reference is
 * used here. RGB inputs/outputs are display-referred sRGB, per glTF color map. */
export type IrisPigment=Record<'upper'|'lower'|'limbus'|'pupil'|'sclera'|'scleraShade',number[]>;
export type IrisBrush={glints:number[][];pool:number[];poolColor:number[];pupil:number[]};
const DEFAULT:IrisBrush={glints:[[-.37,.38,.19,.15,1]],pool:[0,0,1,1,0],poolColor:[1,1,1],pupil:[0,.1,.33,.41]};
export function irisPaint(x:number,y:number,c:IrisPigment,brush:IrisBrush=DEFAULT){
 const mix=(a:number[],b:number[],t:number)=>a.map((u,i)=>u+(b[i]-u)*t);
 const ramp=(a:number,b:number,v:number)=>{const t=Math.min(1,Math.max(0,(v-a)/(b-a)));return t*t*(3-2*t);};
 const ellipse=(p:number[])=>Math.hypot((x-p[0])/p[2],(y-p[1])/p[3]);const d=Math.hypot(x,y),core=ellipse(brush.pupil);
 let iris=mix(c.lower,c.upper,ramp(-.75,.55,y));iris=mix(iris,brush.poolColor,brush.pool[4]*(1-ramp(.23,1.,ellipse(brush.pool))));iris=mix(c.limbus,iris,1-ramp(.79,1,d));iris=mix(iris,c.pupil,1-ramp(.89,1.09,core));for(const p of brush.glints)iris=mix(iris,[.99,.99,.99],p[4]*(1-ramp(.75,1.13,ellipse(p))));
 return mix(mix(c.sclera,c.scleraShade,.55*ramp(.47,.97,y)),iris,1-ramp(.99,1.01,d));
}

/** Same stationary brush for true per-fragment NPR and offline asset. */
export function irisGLSL(c:IrisPigment,brush:IrisBrush=DEFAULT){
 const num=(x:number)=>{if(!Number.isFinite(x))throw Error('Nonfinite iris parameter');return x.toFixed(6);},rgb=(p:number[])=>'vec3('+p.map(num).join(',')+')';
 const e=(p:number[])=>'length((q-vec2('+num(p[0])+','+num(p[1])+'))/vec2('+num(p[2])+','+num(p[3])+'))';
 return 'vec3 blue=mix('+rgb(c.lower)+','+rgb(c.upper)+',smoothstep(-.75,.55,q.y));blue=mix(blue,'+rgb(brush.poolColor)+','+num(brush.pool[4])+'*(1.-smoothstep(.23,1.,'+e(brush.pool)+')));blue=mix('+rgb(c.limbus)+',blue,1.-smoothstep(.79,1.,d));blue=mix(blue,'+rgb(c.pupil)+',1.-smoothstep(.89,1.09,'+e(brush.pupil)+'));'+brush.glints.map(p=>'blue=mix(blue,vec3(.99),'+num(p[4])+'*(1.-smoothstep(.75,1.13,'+e(p)+')));').join('')+'vec3 c=mix('+rgb(c.sclera)+','+rgb(c.scleraShade)+',.55*smoothstep(.47,.97,q.y));c=mix(c,blue,1.-smoothstep(1.-aa,1.+aa,d));';
}
