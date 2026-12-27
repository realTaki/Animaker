import {ribbonChart} from './ribbon-chart';
import {assertSimpleBrush} from './brush-polygon';
import {irisGLSL,irisPaint,irisMarks,irisBrushForSide,type IrisBrush} from '../drawing/iris-paint';
import {depthBrush,opticDisk,type OpticLoops} from './optic-loops';
import {BufferGeometry,Color,DataTexture,RGBAFormat,LinearFilter,DoubleSide,Float32BufferAttribute,Group,Mesh,MeshBasicMaterial,ShaderMaterial,ShapeUtils,Vector2,SRGBColorSpace} from "three";
/** Camera-independent fixed globe and lids bound to a measured neutral facial
 * surface. Every parameter is in this character's physical rest coordinates.
 * The visible opening is a curved almond, with a closed solid behind it and
 * raised, joined upper/lower rims. No camera matrix controls any feature. */
export type FixedEyeSpec={brushCell?:{along:number;across:number};irisBrush?:IrisBrush;restUpperPose?:number;temporalLidRest?:{start:number;end:number;pose:number};closedLash?:{middleMm:number;outerMm:number;tailScale:number;tailRiseMm:number};lowerRimBrush?:number[];lowerLidInk?:number;lowerLashInk?:number;blinkSeam?:{lowerTravel:number;overlapMm:number;tipRelaxation:number};loops?:OpticLoops;nasal:number;temporal:number;innerY:number;outerY:number;upper:number;lower:number;bulge:number;recess:number;irisX:number;irisY:number;irisWidth:number;irisHeight:number;lash:number; socketSeat?:{depth:number;blend:number}; lidSkin?:number; lashMaxDepthSlope?:number; pigment?:{upper:number[],lower:number[],limbus:number[],pupil:number[],sclera:number[],scleraShade:number[]}; irisDepthSlope?:number; art?:{upper:number[][];lower:number[][];crease:number[][];ink:number[][];lowerLashes?:number[][];floor:number;ceiling:number}};
export type FrontSkin=(x:number,y:number)=>number;
export function makeFixedEyeStudy(s:FixedEyeSpec,naturalFront:FrontSkin,orbitalDepth:(x:number,y:number,z:number)=>number=()=>0){
 const plain:FrontSkin=(x,y)=>{const z=naturalFront(x,y);return z-orbitalDepth(x,y,z);};
 const support:FrontSkin=(x,y)=>plain(x,y)-seat(x,y);
 const residual=s.loops?depthBrush(s.loops.depthMm):null;
 const group=new Group();group.name="Fixed globe and lids";const w=s.temporal-s.nasal;
 if(!(w>0&&s.upper>0&&s.lower>0&&s.bulge>0&&s.recess>0&&s.irisWidth>0&&s.irisHeight>0))throw Error("Invalid physical eye");
 if(s.lowerRimBrush&&(s.lowerRimBrush.length!==4||!s.lowerRimBrush.every(Number.isFinite)||Math.min(s.lowerRimBrush[0],s.lowerRimBrush[1])<0||s.lowerRimBrush[2]<0||s.lowerRimBrush[3]>1||s.lowerRimBrush[3]<=s.lowerRimBrush[2]))throw Error('Invalid temporal lower-rim brush');
 const clamp=(x:number)=>Math.max(0,Math.min(1,x)),smooth=(x:number)=>{x=clamp(x);return x*x*(3-2*x)};
 const sample=(line:number[][],t:number)=>{let i=0;while(i<line.length-2&&t>line[i+1][0])i++;const a=line[i],b=line[i+1];return a[1]+(b[1]-a[1])*clamp((t-a[0])/(b[0]-a[0]));};
 const artY=(v:number)=>s.art!.floor+(s.art!.ceiling-s.art!.floor)*v;
 const bounds=(t:number)=>{if(s.art)return [artY(sample(s.art.lower,t)),artY(sample(s.art.upper,t))];const chord=s.innerY+(s.outerY-s.innerY)*t,top=Math.pow(Math.max(0,Math.sin(Math.PI*t)),.80),bot=Math.pow(Math.max(0,Math.sin(Math.PI*t)),.72);return[chord-s.lower*bot,chord+s.upper*top];};
 function seat(x:number,y:number){if(!s.socketSeat)return 0;
  const t=clamp((x-s.nasal)/w),[lo,hi]=bounds(t),dx=Math.max(0,s.nasal-x,x-s.temporal),dy=Math.max(0,lo-y,y-hi);
  return s.socketSeat!.depth*(1-smooth(Math.hypot(dx,dy)/s.socketSeat!.blend));}
 function point(t:number,v:number,side:number,back=false){const x=s.nasal+w*t,[lo,hi]=bounds(t),y=lo+(hi-lo)*v,shape=Math.max(0,Math.sin(Math.PI*t))*Math.max(0,Math.sin(Math.PI*v));let z=support(x,y)+(back?-.0013-s.recess*shape:.00035+s.bulge*shape);
  if(!back&&s.irisDepthSlope!==undefined){const rho=Math.hypot((x-s.irisX)/s.irisWidth,(y-s.irisY)/s.irisHeight),weight=(1-smooth((rho-.74)/.59))*smooth(shape/.27);
   // Fixed iris seating plane inclines less than the temporal sclera. The
   // corneal form flattens over this surface with a continuous annular blend.
   const lens=support(s.irisX,s.irisY)+s.bulge+s.irisDepthSlope*(x-s.irisX)+.00025*(1-rho*rho);z+=(lens-z)*weight;}
  if(residual&&!back){const edge=Math.max(0,Math.min(t,1-t,v,1-v)),blend=smooth(edge/s.loops!.rimBlend);
    z+=residual(t,v)*blend;}return[side*x,y,z];}
 // A real upper-lid strip slides over the fixed cornea for a blink. Three
 // mesh keys follow its curvature; simply lerping two endpoints through the
 // cornea would clip the white/iris in partial poses. Neither eye nor targets
 // use camera position. Targets also survive ordinary binary glTF export.
 const mobile:Mesh[]=[],blinkKeys=[1/3,2/3,1];
 const seam=s.blinkSeam;if(seam&&(!(seam.lowerTravel>0&&seam.lowerTravel<.75)||seam.overlapMm<0||seam.overlapMm>1||seam.tipRelaxation<0||seam.tipRelaxation>1))throw Error('Invalid shared tarsal seam');
 function lowerY(x:number,restY:number,q:number){const t=clamp((x-s.nasal)/w),[lo,hi]=bounds(t);
  return restY+q*((hi-lo)*(seam?.lowerTravel??0)+(seam?.overlapMm??0)*.0005*Math.sin(Math.PI*t));}
 function lidY(x:number,restY:number,q:number){const t=clamp((x-s.nasal)/w),[lo,hi]=bounds(t),d=Math.max(0,s.nasal-x,x-s.temporal),f=1-smooth(d/(w*.19));return restY-((hi-lo)*(1-(seam?.lowerTravel??0))+(seam?.overlapMm??0)*.0005*Math.sin(Math.PI*t))*q*f;}
 function lidZ(x:number,y:number,raised:number){const t=clamp((x-s.nasal)/w),[lo,hi]=bounds(t);if(x<s.nasal||x>s.temporal||y<lo||y>hi)return support(x,y)+raised;
  return Math.max(support(x,y),point(t,clamp((y-lo)/Math.max(1e-9,hi-lo)),1)[2])+raised;}
 // In an authored eye, a partly lowered outer lid can guard the temporal
 // sclera while the central iris remains open. Both are one physical blink.
 const baseRest=s.restUpperPose??0,outerRest=s.temporalLidRest;
 if(!(baseRest>=0&&baseRest<.65)||outerRest&&!(outerRest.start>=0&&outerRest.end>outerRest.start&&outerRest.end<=1&&outerRest.pose>=0&&outerRest.pose<.65))throw Error('Invalid local upper lid rest');
 function restAt(x:number){if(!outerRest)return baseRest;const t=(Math.abs(x)-s.nasal)/w;
  return baseRest+(outerRest.pose-baseRest)*smooth((t-outerRest.start)/(outerRest.end-outerRest.start));}
 function shapeKeys(m:Mesh,fn:(x:number,y:number,z:number,q:number,i:number)=>number[],upper=false){const g=m.geometry,a=g.getAttribute('position');
  const activeRest=upper&&(baseRest>0||(outerRest?.pose??0)>0);
  const state=(q:number)=>{const p:number[]=[];for(let i=0;i<a.count;i++){const x=a.getX(i),t=upper?restAt(x):0;p.push(...fn(x,a.getY(i),a.getZ(i),t+(1-t)*q,i));}return new Float32BufferAttribute(p,3);};
  g.morphAttributes.position=blinkKeys.map((q,k)=>{const b=state(q);b.name=['Blink_1_3','Blink_2_3','Blink'][k];return b;});
  if(activeRest){g.setAttribute('position',state(0));g.computeVertexNormals();}m.updateMorphTargets();mobile.push(m);}
 const lidSkin=new MeshBasicMaterial({color:s.lidSkin??0xffe2ce,side:DoubleSide});
 const colors=s.pigment??{upper:[.24,.20,.19],lower:[.57,.42,.31],limbus:[.13,.10,.10],pupil:[.087,.080,.09],sclera:[.97,.968,.96],scleraShade:[.76,.75,.75]};
 const gl=(v:number[])=>{if(v.length!==3||!v.every(k=>Number.isFinite(k)&&k>=0&&k<=1))throw Error('Invalid eye pigment');return 'vec3('+v.map(x=>x.toFixed(5)).join(',')+')';};
 const partIDs={value:0};
 const markers=s.irisBrush&&irisMarks(s.irisBrush);let markMap:DataTexture|null=null;
 if(markers){const N=160,px=new Uint8Array(N*N*4);for(let j=0;j<N;j++)for(let i=0;i<N;i++){
  const c=markers(2*(i+.5)/N-1,2*(j+.5)/N-1),k=(j*N+i)*4;for(let h=0;h<3;h++)px[k+h]=Math.round(255*c[h]);px[k+3]=255;}
  markMap=new DataTexture(px,N,N,RGBAFormat);markMap.magFilter=markMap.minFilter=LinearFilter;markMap.needsUpdate=true;}
 const makeSclera=(side:"L"|"R")=>new ShaderMaterial({side:DoubleSide,uniforms:{uOpticPart:partIDs,uIrisMarks:{value:markMap}},vertexShader:`varying vec2 q;void main(){q=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,fragmentShader:`uniform float uOpticPart;uniform sampler2D uIrisMarks;varying vec2 q;void main(){float d=length(q);if(uOpticPart>.5){gl_FragColor=d<=1.?vec4(0.,0.,1.,1.):vec4(0.,1.,0.,1.);return;}float aa=max(.008,fwidth(d));${irisGLSL(colors,irisBrushForSide(s.irisBrush,side))}gl_FragColor=vec4(c,1.);}`});
 const scleraLeft=makeSclera("L"),scleraRight=s.irisBrush?.headAlignedGlints?makeSclera("R"):scleraLeft;
 const backShell=new MeshBasicMaterial({color:0x7b5351,side:DoubleSide});
 const upperInk=new MeshBasicMaterial({color:new Color(.012,.009,.018),side:DoubleSide}),lowerInk=new MeshBasicMaterial({color:s.lowerLidInk===undefined?new Color(.25,.17,.18):s.lowerLidInk,side:DoubleSide});
 const lowerLashInk=s.lowerLashInk===undefined?lowerInk:new MeshBasicMaterial({color:s.lowerLashInk,side:DoubleSide});
 function grid(name:string,U:number,V:number,fn:(u:number,v:number)=>number[],mat:MeshBasicMaterial|ShaderMaterial,side:number){const xyz:number[]=[],uv:number[]=[],tri:number[]=[];for(let j=0;j<=V;j++)for(let i=0;i<=U;i++){const p=fn(i/U,j/V);xyz.push(...p);uv.push((side*p[0]-s.irisX)/s.irisWidth,(p[1]-s.irisY)/s.irisHeight);if(i&&j){const c=j*(U+1)+i,a=c-U-2;tri.push(a,a+1,c,a,c,c-1);}}if(side<0)for(let k=0;k<tri.length;k+=3)[tri[k+1],tri[k+2]]=[tri[k+2],tri[k+1]];const g=new BufferGeometry();g.setIndex(tri);g.setAttribute('position',new Float32BufferAttribute(xyz,3));g.setAttribute('uv',new Float32BufferAttribute(uv,2));g.computeVertexNormals();const m=new Mesh(g,mat);m.name=name;group.add(m);return m;}
 function brushPoly(points:number[][],side:number){assertSimpleBrush(points);const outline=points.map(([t,v])=>new Vector2(s.nasal+t*w,artY(v)));const xyz:number[]=[];
  const V=(v:Vector2)=>{const dz=v.x>s.temporal&&s.lashMaxDepthSlope!==undefined?Math.max(support(v.x,v.y),support(s.temporal,v.y)-(v.x-s.temporal)*s.lashMaxDepthSlope):support(v.x,v.y);return[side*v.x,v.y,dz+.00085];};
  function tri(a:Vector2,b:Vector2,c:Vector2,depth:number){if(depth&&Math.max(a.distanceToSquared(b),a.distanceToSquared(c),b.distanceToSquared(c))>9e-6){const ab=a.clone().lerp(b,.5),bc=b.clone().lerp(c,.5),ca=c.clone().lerp(a,.5);tri(a,ab,ca,depth-1);tri(ab,b,bc,depth-1);tri(ca,bc,c,depth-1);tri(ab,bc,ca,depth-1);}else xyz.push(...V(a),...V(b),...V(c));}
  const geo=new BufferGeometry();
  if(s.brushCell){const chart=ribbonChart(outline.map(v=>[v.x,v.y]),s.brushCell.along*w,s.brushCell.across*w);
   for(const [x,y] of chart.vertices)xyz.push(...V(new Vector2(x,y)));geo.setIndex(chart.indices);
  }else for(const [a,b,c] of ShapeUtils.triangulateShape(outline,[]))tri(outline[a],outline[b],outline[c],6);
  geo.setAttribute('position',new Float32BufferAttribute(xyz,3));geo.computeVertexNormals();const mesh=new Mesh(geo,upperInk);mesh.name="Physical tapered upper lash";group.add(mesh);
  const closed=s.closedLash;
  if(closed&&(!(closed.middleMm>0&&closed.outerMm>0&&closed.tailScale>0&&closed.tailScale<=1&&Number.isFinite(closed.tailRiseMm))))throw Error('Invalid closed-lash taper');
  function lane(x:number,y:number){
   const hits:number[]=[];for(let i=0;i<outline.length;i++){const a=outline[i],b=outline[(i+1)%outline.length];if(x<Math.min(a.x,b.x)-1e-9||x>Math.max(a.x,b.x)+1e-9||Math.abs(a.x-b.x)<1e-9)continue;hits.push(a.y+(b.y-a.y)*(x-a.x)/(b.x-a.x));}
   if(hits.length<2)return .5;const lo=Math.min(...hits),hi=Math.max(...hits);return clamp((y-lo)/Math.max(1e-8,hi-lo));
  }
  shapeKeys(mesh,(x,y,z,q)=>{const ax=Math.abs(x),u=(ax-s.nasal)/w,t=clamp(u),[lo,hi]=bounds(t),tip=smooth((t-.72)/.28);
   let ny=lidY(ax,y,q)-q*(seam?.tipRelaxation??0)*tip*Math.max(0,y-hi),nx=ax;
   if(closed){
    // An open lash wing is a broad triangular brush. Compress its real
    // transverse section onto one tarsal seam as it closes; retaining the
    // full open wing creates dangling spikes beyond the two physical lids.
    const q0=restAt(ax),mix=smooth((q-q0)/(1-q0)),tail=Math.max(0,u-1),nasal=Math.max(0,-u);
    const seamY=lo+(hi-lo)*(seam?.lowerTravel??0)+.001*closed.tailRiseMm*(smooth(tail/.14)-.25*smooth(nasal/.15));
    const span=(closed.middleMm+(closed.outerMm-closed.middleMm)*smooth((t-.45)/.52))*.001*
      smooth((u+.14)/.25)*(1-smooth((u-.94)/.24));
    const penY=seamY+span*(lane(ax,y)-.37);
    ny+=(penY-ny)*mix;nx=ax+(s.nasal+w*(t+closed.tailScale*(u-t))-ax)*mix;
   }
   const fade=smooth(Math.abs(ny-y)/.0015);return [side*nx,ny,z*(1-fade)+lidZ(nx,ny,.00138)*fade];},true);}
 for(const side of [-1,1]){
  const sclera=side===1?scleraLeft:scleraRight;
  const first=group.children.length;const panel=grid('Upper eyelid skin',48,12,(t,v)=>{const x=s.nasal+w*t,[lo,hi]=bounds(t),y=hi+(.00006+.00025*v)*Math.sin(Math.PI*t);return[side*x,y,support(x,y)+.0005];},lidSkin,side);
  shapeKeys(panel,(x,y,z,q,i)=>{const ax=Math.abs(x),v=Math.floor(i/49)/12,ny=lidY(ax,y,q*(1-v));return[x,ny,lidZ(ax,ny,.00068)];},true);
  if(seam){
   // Second movable lid closes upward to a common shallow seam. Both skin
   // strips are real geometry with the same three glTF blink keys.
   const lower=grid('Lower eyelid skin',48,12,(t,v)=>{const x=s.nasal+w*t,[lo]=bounds(t),y=lo-(.00006+.00025*(1-v))*Math.sin(Math.PI*t);return[side*x,y,support(x,y)+.00047];},lidSkin,side);
   shapeKeys(lower,(x,y,z,q,i)=>{const ax=Math.abs(x),v=Math.floor(i/49)/12,ny=lowerY(ax,y,q*v);return[x,ny,lidZ(ax,ny,.00062)];});
  }
  if(s.loops){
   const spec=s.loops,ctr:[number,number]=[s.irisX,s.irisY];
   const contour=(f:number):[number,number]=>{const t=.5-.5*Math.cos(2*Math.PI*f),[lo,hi]=bounds(t);return [s.nasal+w*t,f<=.5?hi:lo];};
   const param=(x:number,y:number):[number,number]=>{const t=clamp((x-s.nasal)/w),[lo,hi]=bounds(t);return [t,clamp((y-lo)/Math.max(1e-8,hi-lo))];};
   for(const back of [false,true]){const g=opticDisk(side,spec.rings,spec.sectors,ctr,contour,(x,y)=>{const [t,v]=param(x,y);return point(t,v,side,back)[2];},(x,y)=>[(x-spec.irisAnchorX)/s.irisWidth,(y-s.irisY)/s.irisHeight],back);
    const m=new Mesh(g,back?backShell:sclera);m.name=back?'Globe rear':'Sclera and fixed iris';group.add(m);}
  }else {
   grid("Sclera and fixed iris",48,24,(t,v)=>point(t,v,side),sclera,side);
   grid("Globe rear",48,24,(t,v)=>point(t,1-v,side,true),backShell,side);}

  for(const v of [0,1])grid('Scleral rim wall',s.loops?s.loops.sectors/2:48,2,(t,k)=>{if(s.loops)t=.5-.5*Math.cos(Math.PI*t);const a=point(t,v,side),b=point(t,v,side,true);return a.map((x,j)=>x+(b[j]-x)*k);},backShell,side).userData.rimHalf=v===1?'upper':'lower';
  for(const top of (s.art?[false]:[false,true])){const rimMesh=grid(top?"Raised upper lid":"Lower waterline",55,3,(t,u)=>{const p=point(t,top?1:0,side),a=Math.pow(Math.max(0,Math.sin(Math.PI*t)),.69),th=(top?s.lash*(.43+1.1*t):s.lash*(s.lowerRimBrush?s.lowerRimBrush[0]+(s.lowerRimBrush[1]-s.lowerRimBrush[0])*smooth((t-s.lowerRimBrush[2])/(s.lowerRimBrush[3]-s.lowerRimBrush[2])):.15))*a,sgn=top?1:-1;p[1]+=sgn*th*u;p[2]=support(Math.abs(p[0]),p[1])+.00047+.00038*a*Math.sin(Math.PI*u)+.0001*a;return p;},top?upperInk:lowerInk,side);
   if(!top&&seam)shapeKeys(rimMesh,(x,y,z,q)=>{const ax=Math.abs(x),ny=lowerY(ax,y,q);return[x,ny,lidZ(ax,ny,.00077)];});
   if(top)shapeKeys(rimMesh,(x,y,z,q)=>{const ax=Math.abs(x),ny=lidY(ax,y,q);return[x,ny,lidZ(ax,ny,.00138)];},true);}
  // Optional short tapered lashes grow out of the stationary lower rim. Rest
  // pens are specified in eye-width units; the eyelid, not the camera, carries
  // every lash through the same partial/full blink as its adjacent waterline.
  for(const [t,run,drop,width] of s.art?.lowerLashes??[]){
   if(!(t>0&&t<1&&drop>0&&width>0&&Number.isFinite(run)))throw Error('Invalid lower lash stroke');
   const x0=s.nasal+t*w,[y0]=bounds(t),len=Math.hypot(run,drop),nx=drop/len,ny=run/len;
   const pen=grid('Tapered lower lash',7,2,(f,v)=>{
    const nib=w*width*(.55+.45*Math.sin(Math.PI*f))*(1-f)*(v-.5);
    const x=x0+w*run*f+.20*w*run*f*(1-f)+nib*nx;
    const y=y0+w*.005-w*drop*f+nib*ny;
    return [side*x,y,support(x,y)+.00068];
   },lowerLashInk,side);
   if(seam)shapeKeys(pen,(x,y,z,q)=>{const ax=Math.abs(x),ny=lowerY(ax,y,q);return[x,ny,lidZ(ax,ny,.00078)];});
  }
  if(s.art){brushPoly(s.art.ink,side);const a=s.art;grid('Fine raised lid crease',48,2,(u,v)=>{const t=.10+.74*u,x=s.nasal+t*w,y=artY(sample(a.crease,t))+(v-.5)*.00057*Math.sin(Math.PI*u);return[side*x,y,support(x,y)+.0007];},lowerInk,side);}
  else grid("Tapered outer canthus",8,3,(t,u)=>{const x=s.temporal+w*.085*t,y=s.outerY+s.lash*.31*(1-t)+(u-.5)*s.lash*(1-t);return[side*x,y,support(x,y)+.00055];},upperInk,side);
  for(const part of group.children.slice(first)){part.userData.role=part.name;part.userData.side=side===1?'L':'R';}
 }
 // Standard glTF materials cannot run the live fragment function. Sample
 // the same stationary pigment in vertex space; no painted camera plates.
 function portable(){const mix=(a:number[],b:number[],k:number)=>a.map((v,i)=>v+(b[i]-v)*k),ramp=(a:number,b:number,x:number)=>smooth((x-a)/(b-a));
  for(const m of group.children as Mesh[]){if(m.material!==scleraLeft&&m.material!==scleraRight)continue;const brush=irisBrushForSide(s.irisBrush,m.userData.side);const g=m.geometry,uv=g.getAttribute('uv'),c:number[]=[],color=new Color();
   for(let i=0;i<uv.count;i++){const rgb=irisPaint(uv.getX(i),uv.getY(i),colors,brush);
    color.setRGB(rgb[0],rgb[1],rgb[2],SRGBColorSpace);c.push(color.r,color.g,color.b);}
   g.setAttribute('color',new Float32BufferAttribute(c,3));m.material=new MeshBasicMaterial({vertexColors:true,side:DoubleSide});}
  for(const side of ['L','R']){const parts=group.children.filter(p=>p.userData.side===side);if(parts.length){const eye=new Group();eye.name='Eye.'+side;eye.userData={role:'eye',side};group.add(eye);for(const p of parts)eye.add(p);}}
  return group;
 }
 let blink=-1;
 function setBlink(value:number){const q=clamp(value);if(q===blink)return;blink=q;const pos=q*3;
  for(const m of mobile)if(m.morphTargetInfluences)for(let k=0;k<3;k++)m.morphTargetInfluences[k]=Math.max(0,1-Math.abs(pos-(k+1)));}
 return {group,portable,setBlink,partIDs:(show:boolean)=>{partIDs.value=Number(show);},carve(surface:BufferGeometry,acceptSkin:(index:number,g:BufferGeometry)=>boolean=()=>true){const g=surface.clone(),pos=g.getAttribute('position');for(let i=0;i<pos.count;i++){const x=Math.abs(pos.getX(i)),y=pos.getY(i),z=pos.getZ(i),t=(x-s.nasal)/w;if(!acceptSkin(i,g))continue;pos.setZ(i,z-orbitalDepth(x,y,z)-seat(x,y)*smooth((z-naturalFront(x,y)+.028)/.015));if(t<=0||t>=1)continue;const [lo,hi]=bounds(t),gap=Math.min(y-lo,hi-y);if(gap<0||z<naturalFront(x,y)-Math.max(.02,s.recess*3))continue;pos.setZ(i,pos.getZ(i)-s.recess*smooth(gap/.0024)*smooth(Math.min(t,1-t)*18));}pos.needsUpdate=true;g.computeVertexNormals();g.computeBoundingSphere();return g;}};
}
