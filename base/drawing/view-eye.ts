/** A head-local ink rig. Eyelids are two curves on the visible cheek, not an
 * image quad, nor spherical eyeballs. The inset iris remains behind their
 * aperture and existing hair/skin depth determines the visible portion. Ports
 * the surface-following band principle from the prior Blender drawing study.
 * Coordinates are drawing mm in a measured yaw frame, and y points upward.
 */
import { Vector4 } from "three";
export type InkEye={ends:number[],rim:number[],iris:number[],upper?:number[],lower?:number[],brushTopA?:number[],brushTopB?:number[],brushBottomA?:number[],brushBottomB?:number[]};
export type EyeFrame={degrees:number;near:InkEye;far:InkEye};
export function makeSurfaceEyes(frames:EyeFrame[]){
 if(frames.length<2 || frames.some((f,i)=>!Number.isFinite(f.degrees)||(i>0&&f.degrees<=frames[i-1].degrees)))throw Error("Unordered eye frames");
 for(const f of frames)for(const eye of [f.near,f.far]){
  if(Object.values(eye).some(v=>v.length!==4||v.some(k=>!Number.isFinite(k)))||eye.ends[2]<=eye.ends[0]||eye.iris[2]<=0||eye.iris[3]<=0)throw Error("Invalid eye handles");
 }
 const make=()=>({value:new Vector4()});
 const uniforms={uNearBrushBlend:{value:0},uFarBrushBlend:{value:0},uNearEnds:make(),uNearRim:make(),uNearIris:make(),uFarEnds:make(),uFarRim:make(),uFarIris:make(),uNearUpper:make(),uNearLower:make(),uFarUpper:make(),uFarLower:make(),uNearBrushTopA:make(),uNearBrushTopB:make(),uNearBrushBottomA:make(),uNearBrushBottomB:make(),uFarBrushTopA:make(),uFarBrushTopB:make(),uFarBrushBottomA:make(),uFarBrushBottomB:make()};
 function update(deg:number){
  if(!Number.isFinite(deg))throw Error("Non-finite eye turn");
  const a=Math.abs(deg);let i=0;while(i<frames.length-2&&frames[i+1].degrees<a)++i;
  const reflected=(eye:InkEye):InkEye=>{
   const copy:InkEye={...eye,ends:[-eye.ends[2],eye.ends[3],-eye.ends[0],eye.ends[1]],rim:[-eye.rim[0],eye.rim[1],-eye.rim[2],eye.rim[3]],iris:[-eye.iris[0],...eye.iris.slice(1)]};
   if(eye.upper)copy.upper=[...eye.upper].reverse();if(eye.lower)copy.lower=[...eye.lower].reverse();return copy;};
  const signedKey=(k:number)=>k===0&&deg<0?{degrees:frames[0].degrees,near:reflected(frames[0].far),far:reflected(frames[0].near)}:frames[k];
  const l=signedKey(i),r=signedKey(i+1),t=Math.min(1,Math.max(0,(a-l.degrees)/(r.degrees-l.degrees))),f=t*t*(3-2*t);
  uniforms.uNearBrushBlend.value=(l.near.brushTopA?1:0)*(1-f)+(r.near.brushTopA?1:0)*f;
  uniforms.uFarBrushBlend.value=(l.far.brushTopA?1:0)*(1-f)+(r.far.brushTopA?1:0)*f;
  for(const [who,prefix] of [["near","Near"],["far","Far"]] as const)for(const [part,key] of [["ends","Ends"],["rim","Rim"],["iris","Iris"],["upper","Upper"],["lower","Lower"],["brushTopA","BrushTopA"],["brushTopB","BrushTopB"],["brushBottomA","BrushBottomA"],["brushBottomB","BrushBottomB"]] as const){
   const get=(frame:EyeFrame)=>{
    const x=frame[who],value=x[part];if(value)return value;
    if(part==="upper"||part==="lower"){
     const high=part==="upper",ix=high?0:2;const q=Math.max(.22,Math.min(.78,(x.rim[ix]-x.ends[0])/(x.ends[2]-x.ends[0])));
     return [.18,.38,.62,.82].map(t=>{const h=t<q?t/q:(1-t)/(1-q),end=x.ends[t<q?1:3];return end+(x.rim[ix+1]-end)*h*(2-h);});
    }
    // Missing ink is not located at the world origin. Transport the closest
    // observed stroke relative to this aperture: even during a blend the lid
    // cannot plunge below the eye and reappear at the next key.
    const donor=frames.filter(k=>k[who][part]).sort((a,b)=>Math.abs(a.degrees-frame.degrees)-Math.abs(b.degrees-frame.degrees))[0]?.[who];
    if(!donor)return [0,0,0,0];
    return donor[part]!.map(y=>x.rim[3]+(y-donor.rim[3])*(x.rim[1]-x.rim[3])/Math.max(.001,donor.rim[1]-donor.rim[3]));
   };
   // Monotone Hermite. Angular velocity carries across adjacent measurements;
   // no forced stop or overshoot at interior keys.
   const slope=(a:number,b:number)=>a*b>0?2*a*b/(a+b):0,dt=r.degrees-l.degrees;
   const prev=signedKey(Math.max(i-1,0)),next=signedKey(Math.min(i+2,frames.length-1));
   uniforms[`u${prefix}${key}`].value.fromArray(get(l).map((v,j)=>{
     const y=get(r)[j],g=(y-v)/dt;
     const m=i?slope((v-get(prev)[j])/(l.degrees-prev.degrees),g):g;
     const n=i+2<frames.length?slope(g,(get(next)[j]-y)/(next.degrees-r.degrees)):g;
     return v+(y-v)*(3*t*t-2*t*t*t)+dt*((t*t*t-2*t*t+t)*m+(t*t*t-t*t)*n);
   }));
  }
 }
 update(0);return {uniforms,update};
}
export type LidDrawing={upper:number[][],lower:number[][],ink:number[][],crease:number[][]};
export type EyePaintStyle={sclera:number[],scleraShade:number[],upperInk:number[],lowerInk:number[],limbusCore:number[],irisScale:number[],coreStrength:number,shine:number[],gleam:number[],wingMm:number,lowerWeight:number,nasalRiseMm:number,wingDropMm:number;lidDrawing?:LidDrawing, profileLid?:LidDrawing,wingContour?:number[][],lowerPool?:{color:number[],amount:number,glintStrength:number},lowerLashes?:{t:number,span:number,drop:number,width:number}[]};
export function surfaceEyeGLSL(style:EyePaintStyle){
 const n=(v:number)=>{if(!Number.isFinite(v))throw Error("Invalid eye style");return v.toFixed(5);};
 const pool=style.lowerPool??{color:[0,0,0],amount:0,glintStrength:1};
 const v=(arr:number[])=>'vec'+arr.length+'('+arr.map(n).join(',')+')';
 const master=style.lidDrawing;const profile=style.profileLid??master;
 if(master && (!profile || master.ink.length!==profile.ink.length || master.ink.length<3 || master.ink.length>128))throw Error("Matched closed lid outline landmarks required");
 /** One continuous ink silhouette and its matching aperture, in normalized
  * canthus coordinates. Switch nothing at a particular camera angle. */
 const lidHeader=master?[
   ...(["upper","lower","crease"] as const).map(k=>{const arr=master[k],side=profile![k];return `float drawn_${k}(float x){const vec2 f[${arr.length}]=vec2[](${arr.map(v).join(',')});const vec2 s[${arr.length}]=vec2[](${side.map(v).join(',')});vec2 k[${arr.length}];float yaw=smoothstep(.16,.99,uTurnBasis.y);for(int z=0;z<${arr.length};z++)k[z]=mix(f[z],s[z],yaw);for(int i=1;i<${arr.length};i++){if(x<k[i].x){float t=clamp((x-k[i-1].x)/max(.00001,k[i].x-k[i-1].x),0.,1.);return mix(k[i-1].y,k[i].y,t);}}return k[${arr.length-1}].y;}`;}),
   `float drawnSilhouette(vec2 p,vec2 corners,float width,float gain,float aa){const vec2 k[${master.ink.length}]=vec2[](${master.ink.map(v).join(',')});const vec2 s[${master.ink.length}]=vec2[](${profile!.ink.map(v).join(',')});float yaw=smoothstep(.16,.99,uTurnBasis.y),ds=1e7;bool inside=false;for(int i=0;i<${master.ink.length};i++){int j=(i+1)%${master.ink.length};vec2 a=mix(k[i],s[i],yaw),b=mix(k[j],s[j],yaw);a=vec2(a.x*width,corners.x+a.y*gain);b=vec2(b.x*width,corners.x+b.y*gain);vec2 e=b-a;ds=min(ds,length(p-mix(a,b,clamp(dot(p-a,e)/max(.000001,dot(e,e)),0.,1.))));if((a.y>p.y)!=(b.y>p.y)&&p.x<a.x+(p.y-a.y)*(b.x-a.x)/(b.y-a.y))inside=!inside;}return 1.-smoothstep(-aa,aa,inside?-ds:ds);}`
 ].join('\n'):'';
 return `
uniform float uNearBrushBlend,uFarBrushBlend;
uniform vec4 uNearBrushTopA,uNearBrushTopB,uNearBrushBottomA,uNearBrushBottomB,uFarBrushTopA,uFarBrushTopB,uFarBrushBottomA,uFarBrushBottomB;
uniform vec4 uNearUpper,uNearLower,uFarUpper,uFarLower;
uniform vec4 uNearEnds,uNearRim,uNearIris,uFarEnds,uFarRim,uFarIris;
uniform vec3 uAcross,uAhead,uMiddle;
uniform vec2 uTurnBasis;uniform float uTurnGain,uSemantic;vec2 eyeIDs;
// One smooth arc through its two corners and a measured extremum (world mm).
float eyeArc(float t,float a,float b,float crown,float peak){
 float q=clamp(peak,.22,.78);
 if(t<q){float h=t/q;return mix(a,crown,h*(2.-h));}
 float h=(1.-t)/(1.-q); return mix(b,crown,h*(2.-h));
}
float measuredArc(float t,vec4 samples,float start,float stop){
 float k[6];k[0]=start;k[1]=samples.x;k[2]=samples.y;k[3]=samples.z;k[4]=samples.w;k[5]=stop;
 float ts[6];ts[0]=0.;ts[1]=.18;ts[2]=.38;ts[3]=.62;ts[4]=.82;ts[5]=1.;
 int j=t<.18?0:t<.38?1:t<.62?2:t<.82?3:4;
 float d=ts[j+1]-ts[j],v=clamp((t-ts[j])/d,0.,1.),g=(k[j+1]-k[j])/d;
 float l=j==0?g:(k[j]-k[j-1])/(ts[j]-ts[j-1]),r=j==4?g:(k[j+2]-k[j+1])/(ts[j+2]-ts[j+1]);
 float m=g*l>0.?2.*g*l/(g+l):0.,n=g*r>0.?2.*g*r/(g+r):0.;
 return mix(k[j],k[j+1],v*v*(3.-2.*v))+d*v*(1.-v)*((1.-v)*m-v*n);
}
// Artist ink as an angular ribbon, not a uniform tube offset from the eye.
float brushCurve(vec4 a,vec4 b,float t){
 float x[8];x[0]=a.x;x[1]=a.y;x[2]=a.z;x[3]=a.w;x[4]=b.x;x[5]=b.y;x[6]=b.z;x[7]=b.w;
 float k[8];k[0]=-.14;k[1]=0.;k[2]=.20;k[3]=.40;k[4]=.60;k[5]=.80;k[6]=1.;k[7]=1.14;
 int i=t<0.?0:t<.2?1:t<.4?2:t<.6?3:t<.8?4:t<1.?5:6;
 float d=k[i+1]-k[i],u=clamp((t-k[i])/d,0.,1.),g=(x[i+1]-x[i])/d;
 int before=max(0,i-1),after=min(7,i+2);
 float l=i==0?g:(x[i]-x[before])/(k[i]-k[before]),r=i==6?g:(x[after]-x[i+1])/(k[after]-k[i+1]);
 float m=l*g>0.?2.*l*g/(l+g):0.,n=r*g>0.?2.*r*g/(r+g):0.;
 return mix(x[i],x[i+1],u*u*(3.-2.*u))+d*u*(1.-u)*((1.-u)*m-u*n);
}
float nibBand(vec2 p,vec2 a,vec2 b,float ra,float rb,float aa){
 vec2 d=b-a;float u=clamp(dot(p-a,d)/max(.0001,dot(d,d)),0.,1.);
 return 1.-smoothstep(-aa,aa,length(p-mix(a,b,u))-mix(ra,rb,u));}
float returnNib(vec2 p,vec2 a,vec2 b,vec2 c,float r0,float r1,float aa){
 float ink=0.;vec2 last=a;
 for(int i=1;i<=7;i++){float u=float(i)/7.,v=float(i-1)/7.;vec2 pos=mix(mix(a,b,u),mix(b,c,u),u);
 float rA=mix(r0,r1,smoothstep(.08,1.,v)),rB=mix(r0,r1,smoothstep(.08,1.,u));
 ink=max(ink,nibBand(p,last,pos,rA,rB,aa));last=pos;}return ink;}
${style.wingContour?`float authoredWing(vec2 loc,vec2 span,float aa){
   // Finite, authored brush contour in the outer-canthus tangent frame.
   const vec2 pts[${style.wingContour.length}]=vec2[](${style.wingContour.map(v).join(',')});float ds=1e6;bool interior=false;
   for(int i=0;i<${style.wingContour.length};i++){vec2 a=pts[i]*span,b=pts[(i+1)%${style.wingContour.length}]*span,e=b-a;
    float t=clamp(dot(loc-a,e)/max(.00001,dot(e,e)),0.,1.);ds=min(ds,length(loc-mix(a,b,t)));
    if((a.y>loc.y)!=(b.y>loc.y)){float hit=a.x+(loc.y-a.y)*(b.x-a.x)/(b.y-a.y);if(loc.x<hit)interior=!interior;}}
   return 1.-smoothstep(-aa,aa,interior?-ds:ds);
 }`:''}
${lidHeader}
vec3 surfaceEye(vec3 base,vec2 at,float farEye,inout float drawn){
 vec4 e=mix(uNearEnds,uFarEnds,farEye),r=mix(uNearRim,uFarRim,farEye),ir=mix(uNearIris,uFarIris,farEye);
 vec3 D=(vWorld-uMiddle)/max(length(uAcross),.000001);
 vec3 right=normalize(uAcross)*uTurnBasis.x-normalize(uAhead)*uTurnBasis.y,up=normalize(cross(uAhead,uAcross));
 // Past the last measured tangent keep the drawing on that side of the
 // physical head, not in screen space. The real cheek/temple can eclipse it.
 if(uStaticStudy<.5 && dot(uAhead,cameraPosition-uMiddle)<0.)right=-normalize(uAhead);
 vec2 p=vec2(dot(D,right),dot(D,up));float w=max(.01,e.z-e.x);
 // Optional per-character art controls scale about the measured iris; widths
 // use character units and still produce a single connected aperture.
 vec4 tweak=mix(uNearDrawing,uFarDrawing,farEye);
 p=(p-ir.xy-vec2(tweak.x*(1.-2.*farEye),tweak.y))/tweak.zw+ir.xy;
 float aa=max(.16,.7*fwidth(p.y)),t=(p.x-e.x)/w,tc=clamp(t,0.,1.);
 float hi=eyeArc(tc,e.y,e.w,r.y,(r.x-e.x)/w),lo=eyeArc(tc,e.y,e.w,r.w,(r.z-e.x)/w);
 vec4 upper=mix(uNearUpper,uFarUpper,farEye),lower=mix(uNearLower,uFarLower,farEye);
 hi=measuredArc(tc,upper,e.y,e.w);lo=measuredArc(tc,lower,e.y,e.w);
 float tb=mix(t,1.-t,farEye);
 vec4 ba=mix(uNearBrushBottomA,uFarBrushBottomA,farEye),bb=mix(uNearBrushBottomB,uFarBrushBottomB,farEye),ta=mix(uNearBrushTopA,uFarBrushTopA,farEye),tt=mix(uNearBrushTopB,uFarBrushTopB,farEye);
 float brushOn=mix(uNearBrushBlend,uFarBrushBlend,farEye),edge0=brushCurve(ba,bb,tb),edge1=brushCurve(ta,tt,tb);
 float previously=hi;hi=mix(hi,edge0,brushOn);
 // Taper the two ends of the real opening onto the measured lower ink edge,
 // without pulling up the central lower limbus.
 lo+=brushOn*(hi-previously)*(1.-smoothstep(0.,.18,min(tc,1.-tc)));
 ${master?`vec2 masterEnds=mix(e.yw,e.wy,farEye);float middleY=.5*(e.y+e.w),upperGain=max(1.,r.y-middleY),lowerGain=max(1.,middleY-r.w),baseY=mix(masterEnds.x,masterEnds.y,clamp(tb,0.,1.));
 float masterWeight=1.-farEye*smoothstep(.09,.49,uTurnBasis.y);
 hi=mix(hi,r.w+(r.y-r.w)*drawn_upper(clamp(tb,0.,1.)),masterWeight);
 lo=mix(lo,r.w+(r.y-r.w)*drawn_lower(clamp(tb,0.,1.)),masterWeight);`:''}
 lo=min(lo,hi-.15);
 hi=mix(hi,lo+.3,uClosed);
 float inside=smoothstep(-aa,aa,min(min(p.y-lo,hi-p.y),min(t,1.-t)*w));
 float temporal=mix(tc,1.-tc,farEye);
 vec3 ball=mix(${v(style.sclera)},${v(style.scleraShade)},smoothstep(-aa,aa,p.y-hi+2.8));
 vec2 q=(p-ir.xy)/ir.zw;float rho=length(q);
 // Re-use the original iris pigment and reflected dome, independent of lid widths.
 // Iris highlights follow the screen light when the head passes through front.
 vec2 lightQ=vec2(q.x*(uSlant.x<0.?-1.:1.),q.y);
 vec2 d=lightQ*${v(style.irisScale)};float edge=(rho-1.)*9.5;
 vec3 shade=irisColor(d,edge,farEye*smoothstep(.04,.27,uTurnBasis.y));
 float slim=clamp(1.-ir.z/ir.w,0.,1.);
 // Maintain the dark axis of the limbus and pupil at grazing angles.
 float core=(1.-smoothstep(.15,.44,abs(lightQ.x-.04)))*(1.-smoothstep(.45,.83,abs(q.y-.02)));
 shade=mix(shade,${v(style.limbusCore)},core*slim*${n(style.coreStrength)});
 float poolArc=-.53+.18*q.x*q.x;
 float poolMask=(1.-smoothstep(.17,.37,abs(q.y-poolArc)))*(1.-smoothstep(.72,.95,rho))*(1.-smoothstep(.36,.70,slim))*(1.-smoothstep(.28,.55,q.y+.73)*(1.-smoothstep(.20,.35,abs(q.x))));
 shade=mix(shade,${v(pool.color)},poolMask*${n(pool.amount)});
 float shine=1.-smoothstep(.74,1.06,length((lightQ-${v(style.shine.slice(0,2))})/(${v(style.shine.slice(2))}*(1.-vec2(.34,.23)*slim))));
 float gleam=1.-smoothstep(.60,1.10,length((lightQ-${v(style.gleam.slice(0,2))})/${v(style.gleam.slice(2))}));
 shade=mix(shade,vec3(1),max(shine,gleam*.70)*${n(pool.glintStrength)});gBright=max(gBright,inside*(shine*.32+.023));
 shade=mix(shade,vec3(.08,.10,.21),.26*smoothstep(hi-4.,hi,p.y));
 ball=mix(ball,shade,smoothstep(-aa,aa,(1.-rho)*min(ir.z,ir.w)));
 vec3 c=mix(base,ball,inside*(1.-smoothstep(.90,1.,uClosed)));
 float lineWidth=mix(.34,.58,smoothstep(.1,.55,temporal));
 float low=smoothstep(-aa,aa,lineWidth-abs(p.y-lo))*smoothstep(0.,.10,t)*(1.-smoothstep(.87,1.,t));
 c=mix(c,${v(style.lowerInk)},low*${n(style.lowerWeight)}*(1.-uClosed)*mix(1.,smoothstep(.04,.28,temporal),uTurnBasis.y));
 float thickness=(1.29+3.10*sqrt(max(0.,sin(3.14159*tc))))*(.53+1.05*temporal)+1.45*smoothstep(.53,.90,temporal);
 float pen=smoothstep(-aa,aa,min(min(p.y-hi+.22,hi+thickness-p.y),min(tc+.02,1.02-t)*w))*step(-.012,t);
 float thickTail=1.4*smoothstep(.52,.95,temporal);
 pen=max(pen,smoothstep(-aa,aa,min(min(p.y-hi,hi+thickness+thickTail-p.y),min(t,1.-t)*w)));
 float wingT=mix(t,1.-t,farEye),end=mix(e.w,e.y,farEye),wingW=${n(style.wingMm)}*mix(1.,.715,farEye);
 float run=(wingT-1.)*w,stroke=clamp(run/wingW,0.,1.);
 float wingY=end+2.1+2.25*stroke;
 float wing=smoothstep(-aa,aa,min(min(run,wingW-run),(1.-stroke)*3.75-abs(p.y-wingY)));
 // A tapering upper-lid crease sits above the aperture, not across the brow.
 float bend=sin(3.14159*clamp((temporal-.07)/.81,0.,1.));
 float crease=smoothstep(-aa,aa,.41*bend-abs(p.y-hi-(3.4+3.8*bend))) * smoothstep(.03,.19,temporal)*(1.-smoothstep(.70,.90,temporal));
 ${master?`float cr=drawn_crease(clamp(tb,0.,1.)),lineAlpha=smoothstep(.035,.12,tb)*(1.-smoothstep(.57,.71,tb));
 crease=mix(crease,lineAlpha*(1.-smoothstep(.22,.22+aa,abs(p.y-(r.w+(r.y-r.w)*cr)))),masterWeight);`:''}
 c=mix(c,vec3(.36,.26,.26),crease*(1.-uClosed)*.75);
 float tu=clamp((temporal-.66)/.27,0.,1.);float spike=smoothstep(-aa,aa,.67*(1.-tu)-abs(p.y-hi-thickness*.80-tu*3.1))*smoothstep(.65,.72,temporal)*(1.-smoothstep(.89,.94,temporal));
 pen=max(spike,max(pen,wing));
 // Central span follows the observed stroke. Ends converge to one point:
 // nasal tip rises into the root, temporal tip travels *out* then folds back.
 float shoulder=brushCurve(ba,bb,.82),nasal=brushCurve(ba,bb,.14);
 float pt=mix(edge0,lo+.3,uClosed),strokeWidth=max(0.,edge1-edge0);
 float nasalMix=1.-smoothstep(-.025,.13,tb),tailMix=smoothstep(.80,1.03,tb);
 float tap=smoothstep(-.04,.11,tb)*(1.-smoothstep(.89,1.035,tb));
 float y0=mix(pt,nasal-${n(style.nasalRiseMm)}+${n(style.nasalRiseMm)}*clamp((tb+.04)/.17,0.,1.),nasalMix*(1.-uClosed));
 y0=mix(y0,mix(shoulder,end,clamp((tb-.80)/.23,0.,1.)),tailMix*(1.-uClosed));
 float bw=strokeWidth*tap*(1.-.53*uClosed);float measured=smoothstep(-aa,aa,bw*.5-abs(p.y-(y0+bw*.5)))*smoothstep(0.,.18,tap);
 // A temporal lash is a changing-width pen stroke: broad root, outward
 // shoulder, then turn back *towards the iris* and descend to a fine tip.
 float jaw=mix(1.,smoothstep(2.,16.,w),farEye), ext=min(${n(style.wingMm)}*.58,w*.085)*jaw;
 float drop=min(${n(style.wingDropMm)}*(.8+.47*uTurnBasis.y),.53*(r.y-r.w));
 vec2 z=vec2(w*tb,p.y), tip=vec2(w+ext,end+.7), exitTip=vec2(w-.07*w,end-drop);
 float penRoot=mix(brushCurve(ba,bb,.85)+.5*(brushCurve(ta,tt,.85)-brushCurve(ba,bb,.85)),hi+1.,1.-brushOn);
 float width=min(1.95,.115*w)*jaw,wingFold=returnNib(z,vec2(.85*w,penRoot),tip+vec2(.64*ext,.22*width),exitTip,width,.015,aa);
 ${style.wingContour?'wingFold=authoredWing(z-vec2(w,end),vec2(w,max(1.,r.y-r.w))*mix(1.,jaw,farEye),aa);':''}
 float shortLower=nibBand(z,vec2(.83*w,lo),vec2(.92*w,end-drop*.91),.32*jaw,.02,aa)*smoothstep(.68,.88,temporal);
 c=mix(c,${v(style.lowerInk)},shortLower*.68*(1.-uClosed));
 // Optional fine strokes anchored on the existing lower-lid curve. On a
 // grazing turn their length shrinks, not the whole eye's pigment.
 ${(style.lowerLashes||[]).map(a=>`{float pos=${n(a.t)},t0=mix(pos,1.-pos,farEye),sy=measuredArc(t0,lower,e.y,e.w);
 vec2 start=vec2(pos*w,sy-.23);float lengthScale=mix(1.,.6,uTurnBasis.y)*mix(1.,.44,farEye);
 float mark=nibBand(z,start,start+vec2(${n(a.span)},-${n(a.drop)})*lengthScale,${n(a.width)},.025,aa);
 c=mix(c,${v(style.upperInk)},mark*(1.-uClosed)*.72);}`).join('\n')}

 float tailGate=mix(1.,1.-smoothstep(.85,1.02,tb),jaw);
 pen=max(mix(pen*tailGate,measured,brushOn),wingFold*(1.-uClosed));
 ${master?`float oneInk=drawnSilhouette(vec2(w*tb,p.y),vec2(r.w,r.y),w,max(1.,r.y-r.w),aa);
 pen=mix(pen,oneInk,masterWeight*(1.-smoothstep(.02,.80,uClosed)));`:''}
 c=mix(c,${v(style.upperInk)},pen);
 eyeIDs=max(eyeIDs,vec2(inside,inside*smoothstep(-aa,aa,(1.-rho)*min(ir.z,ir.w))))*(1.-uClosed);
 drawn=max(drawn,max(inside,pen));return c;
}
`;
}
