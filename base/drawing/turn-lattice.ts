import {DataTexture, LinearFilter, RGBAFormat, UnsignedByteType, Vector2, Vector4} from "three";
export type TurnLattice={grid:number[],bounds:number[][],unit:number,angles:number[],rg:string};
/** Smooth 3D head-relative shape keys derived from measured landmarks. Input is
 * a tiny grid of vector displacements, never a picture, alpha mask or billboard.
 * Foldovers are checked in QA. Outside the measured front hemisphere fade to
 * the neutral sculpt. Mirroring uses the head's *own* right/forward/up axes.
 */
export function makeTurnLattice(s:TurnLattice) {
 const [h,w]=s.grid,n=s.angles.length;
 if (!(w>=3&&h>=3&&n>=2&&s.unit>0&&s.angles[0]===0&&s.angles.at(-1)===90&&s.angles.every((a,i)=>!i||a>s.angles[i-1])))throw Error("Invalid turn lattice");
 const raw=atob(s.rg);if(raw.length!==w*h*n*2)throw Error("Truncated turn lattice");
 const rgba=new Uint8Array(w*h*n*4);
 for(let i=0;i<w*h*n;i++){rgba[4*i]=raw.charCodeAt(2*i);rgba[4*i+1]=raw.charCodeAt(2*i+1);rgba[4*i+3]=255;}
 const influence={value:1};
 const tex=new DataTexture(rgba,w,h*n,RGBAFormat,UnsignedByteType);tex.minFilter=tex.magFilter=LinearFilter;tex.generateMipmaps=false;tex.needsUpdate=true;
 const uLatticeTurn={value:new Vector4()},uTurnBasis={value:new Vector2()};
 function setYaw(signed:number){
  if(!Number.isFinite(signed))throw Error("Non-finite camera yaw");
  const aa=Math.abs(signed),sgn=signed<0?-1:1;let i=0;while(i<n-2&&s.angles[i+1]<aa)i++;
  const t=Math.min(1,Math.max(0,(aa-s.angles[i])/(s.angles[i+1]-s.angles[i])));
  const fade=Math.min(1,Math.max(0,(118-aa)/28));
  uLatticeTurn.value.set(i,i+1,t*t*(3-2*t),fade*fade*(3-2*fade));uTurnBasis.value.set(Math.cos(aa*Math.PI/180)*sgn,Math.sin(aa*Math.PI/180));
 }
 const glsl=`
 uniform float uTurnGain;uniform sampler2D uTurnGrid;uniform vec4 uLatticeTurn;uniform vec2 uTurnBasis;
 vec3 fittedTurn(vec3 at, vec3 centre,vec3 across,vec3 ahead){
   float mm=length(ahead);if(mm<0.00001||uLatticeTurn.w<0.001)return vec3(0.);
   vec3 right=normalize(across)*uTurnBasis.x-normalize(ahead)*uTurnBasis.y,up=normalize(cross(ahead,across));
   vec3 off=(at-centre)/mm;vec2 p=vec2(dot(off,right),dot(off,up));
   vec2 uv=(p-vec2(${s.bounds[0].map(v=>v.toFixed(4))}))/vec2(${s.bounds[1].map((v,i)=>(v-s.bounds[0][i]).toFixed(4))});
   if(any(lessThan(uv,vec2(0.)))||any(greaterThan(uv,vec2(1.))))return vec3(0.);
   vec2 st=(uv*vec2(${(w-1).toFixed(1)},${(h-1).toFixed(1)})+.5)/vec2(${w.toFixed(1)},${(h*n).toFixed(1)});
   vec2 a=texture2D(uTurnGrid,st+vec2(0.,uLatticeTurn.x/${n.toFixed(1)})).rg;
   vec2 b=texture2D(uTurnGrid,st+vec2(0.,uLatticeTurn.y/${n.toFixed(1)})).rg;
   vec2 d=(mix(a,b,uLatticeTurn.z)*255.-128.)*${s.unit.toFixed(5)};
   return mm*uTurnGain*uLatticeTurn.w*(right*d.x+up*d.y);
 }`;
 return {glsl,setYaw,influence,uniforms:{uTurnGain:influence,uTurnGrid:{value:tex},uLatticeTurn,uTurnBasis},dispose:()=>tex.dispose()};
}
