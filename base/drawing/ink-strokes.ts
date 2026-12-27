import {Vector4} from "three";
export type StrokePose={yaw:number;curves:number[][][]};
/** Head-local, open cubic pen strokes. Reuse for brows, an interior nose edge,
 * folds or other drawn accents; they paint the actual opaque face, not cards. */
export function makeInkStrokes(keys:StrokePose[],opposite:number[]=keys[0].curves.map((_,i)=>i)){
 const n=keys[0].curves.length;if(!n||keys.length<2||keys.some((f,i)=>f.curves.length!==n||(i>0&&f.yaw<=keys[i-1].yaw)||f.curves.some(c=>c.length!==4||c.some(p=>p.length!==3||p.some(x=>!Number.isFinite(x))))))throw Error("Invalid cubic drawing");
 const value=Array.from({length:n*4},()=>new Vector4());function update(signed:number){const y=Math.abs(signed);let i=0;while(i<keys.length-2&&y>keys[i+1].yaw)i++;const l=keys[i],r=keys[i+1],q=Math.max(0,Math.min(1,(y-l.yaw)/(r.yaw-l.yaw))),s=q*q*(3-2*q);
  for(let c=0;c<n;c++)for(let j=0;j<4;j++){const start=signed<0&&i===0?l.curves[opposite[c]][j]:l.curves[c][j]; const a=signed<0&&i===0?[-start[0],start[1],start[2]]:start,b=r.curves[c][j];value[4*c+j].set(a[0]+(b[0]-a[0])*s,a[1]+(b[1]-a[1])*s,a[2]+(b[2]-a[2])*s,0);}}
 update(0);return {uniforms:{uArtInk:{value}},update};
}
export function inkStrokeGLSL(count:number){return `
 uniform vec4 uArtInk[${4*count}];
 float strokeMark(vec2 p,int group,float aa){
   int j=group*4; vec3 v=uArtInk[j].xyz,b=uArtInk[j+1].xyz,c=uArtInk[j+2].xyz,d=uArtInk[j+3].xyz,a=v;float result=0.;
   for(int i=1;i<=14;++i){float t=float(i)/14.,s=1.-t;vec3 w=s*s*s*a+3.*s*s*t*b+3.*s*t*t*c+t*t*t*d;
    vec2 e=w.xy-v.xy;float k=clamp(dot(p-v.xy,e)/max(.00001,dot(e,e)),0.,1.);float width=mix(v.z,w.z,k);
    result=max(result,smoothstep(-aa,aa,width-length(p-v.xy-k*e))*smoothstep(0.,aa,width));v=w;}
   return result;}
`;}
