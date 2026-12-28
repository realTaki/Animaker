import {chartPaint,type CurveBrush,type CelRegion} from './chart-strokes';
/** Stationary pigment on the actual corneal chart (scleral coordinate measured
 * in iris radii). No view vector, camera frame, or 2D character reference is
 * used here. RGB inputs/outputs are display-referred sRGB, per glTF color map. */
export type IrisPigment=Record<'upper'|'lower'|'limbus'|'pupil'|'sclera'|'scleraShade',number[]>;
export type UnderLidWash={rim:number[][];depth:number;feather:number;strength:number};
export type IrisBrush={underLidWash?:UnderLidWash;headAlignedGlints?:boolean;glints:number[][];pool:number[];poolColor:number[];pupil:number[];pupilFill?:{shape:number[];color:number[];strength:number};wash?:number[];markings?:{paths:CurveBrush[];regions:CelRegion[]}};
/** Anatomical optical charts point from nose to temple on both eyes. A painted
 * catchlight can instead share one lateral origin on the head (a common
 * drawing convention). Only the lobes of light change chart coordinates:
 * never mirror the pupil, iris shading, or the globe itself. */
export function irisBrushForSide(brush:IrisBrush|undefined,side:'L'|'R'):IrisBrush|undefined{
 if(!brush||!brush.headAlignedGlints||side==='L')return brush;
 return {...brush,glints:brush.glints.map(([x,...rest])=>[-x,...rest])};
}
// The same authored cubic pen/wash works on corneal, ear and other surface
// charts. Compile once per authored brush, never once per rendered texel.
const markCache=new WeakMap<IrisBrush,(x:number,y:number)=>number[]>();
const checkedBrushes=new WeakSet<IrisBrush>();
function checkBrush(b:IrisBrush){
 if(checkedBrushes.has(b))return;
 const w=b.underLidWash;
 if(w&&(!(w.depth>0&&w.feather>0&&Number.isFinite(w.depth+w.feather)&&w.strength>=0&&w.strength<=1)||w.rim.length<2||w.rim.length>24||w.rim.some((p,i)=>p.length!==2||!p.every(Number.isFinite)||(i>0&&p[0]<=w.rim[i-1][0]))))throw Error("Invalid stationary upper-lid wash");
 const f=b.pupilFill;
 if(f&&(f.shape.length!==4||!f.shape.every(Number.isFinite)||!(f.shape[2]>0&&f.shape[3]>0)||f.color.length!==3||!f.color.every(x=>Number.isFinite(x)&&x>=0&&x<=1)||!(f.strength>=0&&f.strength<=1)))throw Error('Invalid pupil fill in optical chart');
 checkedBrushes.add(b);
}
export function irisMarks(b:IrisBrush){checkBrush(b);if(!b.markings)return null;let f=markCache.get(b);
 if(!f){f=chartPaint(b.markings.paths,b.markings.regions);markCache.set(b,f);}return f;}
const DEFAULT:IrisBrush={glints:[[-.37,.38,.19,.15,1]],pool:[0,0,1,1,0],poolColor:[1,1,1],pupil:[0,.1,.33,.41]};
/** Invert a fixed meridional pigment chart. Positive scale preserves the
 * optical surface topology; the geometry, eyelid seats and the camera are
 * entirely independent from the shape of the dark iris boundary. */
export function irisMeridian(u:number,v:number,p:{startY:number;endY:number;lowerWidth:number;lowerOffset:number;verticalScale?:number;restCenterX?:number}):[number,number]{
 const sy=p.verticalScale??1,cx=p.restCenterX??0;if(!(p.startY>p.endY&&p.lowerWidth>0&&Number.isFinite(sy)&&sy>0&&Number.isFinite(cx)))throw Error('Invalid optical meridian');
 let t=Math.max(0,Math.min(1,(p.startY-v)/(p.startY-p.endY)));t=t*t*(3-2*t);
 return [(u-cx-t*p.lowerOffset)/(1+t*(p.lowerWidth-1)),v/sy];
}
export function irisPaint(x:number,y:number,c:IrisPigment,brush:IrisBrush=DEFAULT){
 const mix=(a:number[],b:number[],t:number)=>a.map((u,i)=>u+(b[i]-u)*t);
 const ramp=(a:number,b:number,v:number)=>{const t=Math.min(1,Math.max(0,(v-a)/(b-a)));return t*t*(3-2*t);};
 const ellipse=(p:number[])=>Math.hypot((x-p[0])/p[2],(y-p[1])/p[3]);const d=Math.hypot(x,y),core=ellipse(brush.pupil);
 const w=brush.wash??[-.75,.55,.79];let iris=mix(c.lower,c.upper,ramp(w[0],w[1],y));iris=mix(iris,brush.poolColor,brush.pool[4]*(1-ramp(.23,1.,ellipse(brush.pool))));const draw=irisMarks(brush);if(draw&&d<1){const k=draw(x,y);iris=iris.map((v,i)=>v*k[i]);}iris=mix(c.limbus,iris,1-ramp(w[2],1,d));iris=mix(iris,c.pupil,1-ramp(.89,1.09,core));if(brush.pupilFill){const f=brush.pupilFill;iris=mix(iris,f.color,f.strength*(1-ramp(.70,1.,ellipse(f.shape)))*(1-ramp(.89,1.09,core)));}for(const p of brush.glints)iris=mix(iris,[.99,.99,.99],p[4]*(1-ramp(.75,1.13,ellipse(p))));
 const sw=brush.underLidWash;let shade=.55*ramp(.47,.97,y);
 if(sw){let rim=sw.rim[0][1];for(let i=1;i<sw.rim.length;i++){const a=sw.rim[i-1],b=sw.rim[i];rim+=(b[1]-a[1])*Math.max(0,Math.min(1,(x-a[0])/(b[0]-a[0])));}
  shade=sw.strength*(1-ramp(sw.depth-sw.feather/2,sw.depth+sw.feather/2,rim-y));}
 return mix(mix(c.sclera,c.scleraShade,shade),iris,1-ramp(.99,1.01,d));
}

/** Same stationary brush for true per-fragment NPR and offline asset. */
export function irisGLSL(c:IrisPigment,brush:IrisBrush=DEFAULT){checkBrush(brush);
 const num=(x:number)=>{if(!Number.isFinite(x))throw Error('Nonfinite iris parameter');return x.toFixed(6);},rgb=(p:number[])=>'vec3('+p.map(num).join(',')+')';
 const e=(p:number[])=>'length((q-vec2('+num(p[0])+','+num(p[1])+'))/vec2('+num(p[2])+','+num(p[3])+'))';
 const sw=brush.underLidWash;
 const rim=sw?sw.rim.slice(1).reduce((q,b,i)=>{const a=sw.rim[i];return q+'+('+num(b[1]-a[1])+')*clamp((q.x-('+num(a[0])+'))/'+num(b[0]-a[0])+',0.,1.)';},num(sw.rim[0][1])):'';
 const shade=sw?num(sw.strength)+'*(1.-smoothstep('+num(sw.depth-sw.feather/2)+','+num(sw.depth+sw.feather/2)+',('+rim+')-q.y))':'.55*smoothstep(.47,.97,q.y)';
 const w=brush.wash??[-.75,.55,.79];return 'vec3 blue=mix('+rgb(c.lower)+','+rgb(c.upper)+',smoothstep('+num(w[0])+','+num(w[1])+',q.y));blue=mix(blue,'+rgb(brush.poolColor)+','+num(brush.pool[4])+'*(1.-smoothstep(.23,1.,'+e(brush.pool)+')));'+(brush.markings?'if(d<1.)blue*=texture2D(uIrisMarks,clamp(q*.5+.5,0.,1.)).rgb;':'')+'blue=mix('+rgb(c.limbus)+',blue,1.-smoothstep('+num(w[2])+',1.,d));blue=mix(blue,'+rgb(c.pupil)+',1.-smoothstep(.89,1.09,'+e(brush.pupil)+'));'+(brush.pupilFill?'blue=mix(blue,'+rgb(brush.pupilFill.color)+','+num(brush.pupilFill.strength)+'*(1.-smoothstep(.70,1.,'+e(brush.pupilFill.shape)+'))*(1.-smoothstep(.89,1.09,'+e(brush.pupil)+')));':'')+brush.glints.map(p=>'blue=mix(blue,vec3(.99),'+num(p[4])+'*(1.-smoothstep(.75,1.13,'+e(p)+')));').join('')+'vec3 c=mix('+rgb(c.sclera)+','+rgb(c.scleraShade)+','+shade+');c=mix(c,blue,1.-smoothstep(1.-aa,1.+aa,d));';
}
