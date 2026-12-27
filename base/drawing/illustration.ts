import * as T from 'three';
/** Diffuse illustrative fill. Surface normals come from the posed 3D mesh.
 * Short pen edges are computed on the real image, not drawn per camera angle.
 * No bitmap of the reference enters the scene or shader.
 */
export function illustratedFill(c:T.Color,low:readonly [number,number,number],keyWorld?:readonly [number,number,number]){
 if(keyWorld&&(keyWorld.length!==3||!keyWorld.every(Number.isFinite)||Math.hypot(...keyWorld)===0))throw Error('Expected finite nonzero world key direction');
 const m=new T.MeshBasicMaterial({color:c,side:T.DoubleSide});
 // This hook adds only varyings and colour. No position or depth edits.
 m.userData.physicalPenColorOnly=true;
 m.onBeforeCompile=s=>{
  s.vertexShader='varying vec3 vIllustrationNormal;\n'+s.vertexShader.replace('#include <defaultnormal_vertex>','#include <defaultnormal_vertex>\n vIllustrationNormal = normalize(transformedNormal);');
  if(keyWorld)s.uniforms.uIllustrationKey={value:new T.Vector3(...keyWorld).normalize()};
  s.fragmentShader=(keyWorld?'uniform vec3 uIllustrationKey;\n':'')+'varying vec3 vIllustrationNormal;\n'+s.fragmentShader.replace('#include <color_fragment>',`#include <color_fragment>
   vec3 wn=normalize(vIllustrationNormal)*(gl_FrontFacing?1.0:-1.0);
   float wl=dot(wn,normalize(${keyWorld?'mat3(viewMatrix)*uIllustrationKey':'vec3(-.47,.69,.56)'}));
   float shadow=1.-smoothstep(-.12,.15,wl);
   diffuseColor.rgb *= mix(vec3(1.),vec3(${low.map(v=>v.toFixed(4)).join(',')}),shadow);
  `);
 };
 m.customProgramCacheKey=()=>low.join('-')+(keyWorld?'-world-'+keyWorld.join(','):'');return m;
}
/** Optional physical-edge pass for manufactured, ordinarily skinned meshes.
 * Like Pilot's silhouette ink, it must follow the real posed surface. Unlike
 * a swollen outline hull, the additional pass uses actual nearest-surface
 * depth and an explicit semantic-group ID buffer. It never edits geometry
 * or depends on the camera's yaw, and default settings retain legacy colour
 * edges. A caller with shader-deformed geometry must reproduce deformation
 * in its ID/depth pass; this helper expects ordinary opaque Three mesh
 * skinning (not alpha cutouts or transparent materials).
 */
export type PenOptions={
 widthPx?:number;strength?:number;ink?:readonly [number,number,number];
 /** World-unit discontinuity needed for an interior depth crease. */
 depthThreshold?:number;depthStrength?:number;groupStrength?:number;
 /** Supply stable semantic IDs; related surfaces/detail strokes may share an ID. */
 group?:(mesh:T.Mesh)=>string;
};
export function penPass(r:T.WebGLRenderer,scene:T.Scene,camera:T.Camera,options:PenOptions={}){
 const width=options.widthPx??1.26,strength=options.strength??.91,hue=options.ink??[.053,.037,.030],cutDepth=options.depthThreshold??.008,depthGain=options.depthStrength??.88,groupGain=options.groupStrength??.76;
 if(!Number.isFinite(width)||width<=0||!Number.isFinite(strength)||strength<0||strength>1||hue.length!==3||!hue.every(x=>Number.isFinite(x)&&x>=0&&x<=1)||!Number.isFinite(cutDepth)||cutDepth<=0||![depthGain,groupGain].every(x=>Number.isFinite(x)&&x>=0&&x<=1))throw Error('Invalid physical pen configuration');
 const enhanced=!!options.group;
 const target=new T.WebGLRenderTarget(1,1,{depthBuffer:true,samples:4});
 const idTarget=enhanced?new T.WebGLRenderTarget(1,1,{depthBuffer:true,minFilter:T.NearestFilter,magFilter:T.NearestFilter}):null;
 if(idTarget)idTarget.depthTexture=new T.DepthTexture(1,1,T.UnsignedIntType);
 const serials=new Map<string,number>(),ids=new Map<string,T.MeshBasicMaterial>();
 const material=(id:string,side:T.Side)=>{
  const key=id+':'+side,previous=ids.get(key);if(previous)return previous;
  // An injective 24-bit ID, with neighbouring serials spread across colour
  // space. ID values are linear, unlit, no colour/texture/tonemap dependence.
  let k=serials.get(id);if(k===undefined){if(serials.size>=0xfffffe)throw Error('Too many semantic pen groups');k=((serials.size+1)*0x654321)&0xffffff;serials.set(id,k);}
  const c=new T.Color().setRGB(((k>>>16)&255)/255,((k>>>8)&255)/255,(k&255)/255,T.LinearSRGBColorSpace);
  const m=new T.MeshBasicMaterial({color:c,side,toneMapped:false});ids.set(key,m);return m;
 };
 const pass=new T.Scene(),oc=new T.OrthographicCamera(-1,1,1,-1,0,1);
 const mat=new T.ShaderMaterial({transparent:true,depthTest:false,depthWrite:false,
  uniforms:{sceneInk:{value:target.texture},sceneId:{value:idTarget?.texture??target.texture},sceneDepth:{value:idTarget?.depthTexture??target.texture},texel:{value:new T.Vector2(1,1)},widthPx:{value:width},strength:{value:strength},inkColor:{value:new T.Vector3(...hue)},usePhysical:{value:enhanced?1:0},depthCut:{value:cutDepth},depthGain:{value:depthGain},groupGain:{value:groupGain},clipRange:{value:new T.Vector2(.01,20)},perspective:{value:0}},
  vertexShader:'varying vec2 coord; void main(){coord=uv;gl_Position=vec4(position.xy,0.,1.);}',
  fragmentShader:`varying vec2 coord;uniform sampler2D sceneInk,sceneId,sceneDepth;uniform vec2 texel,clipRange;uniform vec3 inkColor;uniform float widthPx,strength,usePhysical,depthCut,depthGain,groupGain,perspective;
  float depthMetres(vec2 p){float z=texture2D(sceneDepth,p).r;return mix(clipRange.x+z*(clipRange.y-clipRange.x),(clipRange.x*clipRange.y)/max(.0001,clipRange.y-z*(clipRange.y-clipRange.x)),perspective);}
  void main(){
   vec4 c=texture2D(sceneInk,coord); if(c.a<.01){gl_FragColor=vec4(0);return;}
   vec3 col=c.rgb/max(.001,c.a);float edge=0.,cut=0.,physical=0.,groupEdge=0.;
   vec3 frontId=texture2D(sceneId,coord).rgb;float frontDepth=depthMetres(coord);
   for(int i=0;i<8;i++){
    if(i>=4 && usePhysical<.5)continue;
    vec2 dir=i==0?vec2(1,0):i==1?vec2(-1,0):i==2?vec2(0,1):i==3?vec2(0,-1):i==4?vec2(.707,.707):i==5?vec2(-.707,.707):i==6?vec2(.707,-.707):vec2(-.707,-.707);
    vec2 d=dir*texel*widthPx;
    vec4 n=texture2D(sceneInk,coord+d);cut=max(cut,max(0.,c.a-n.a));
    vec3 nc=n.rgb/max(.001,n.a);
    if(n.a>.6)edge=max(edge,dot(nc-col,vec3(.24,.56,.20)));
    if(usePhysical>.5 && n.a>.7 && c.a>.7){
     float ahead=depthMetres(coord+d),behind=depthMetres(coord-d);
     // A uniformly inclined surface has almost zero second difference.
     // Prefer actual discontinuous occlusion over tracing every gradient.
     float jump=max(0.,ahead-frontDepth),bend=max(0.,ahead+behind-2.*frontDepth);
     physical=max(physical,smoothstep(depthCut,depthCut*2.4,jump)*smoothstep(depthCut*.6,depthCut*1.5,bend));
     vec3 nid=texture2D(sceneId,coord+d).rgb;
     float changed=step(.035,length(nid-frontId));
     // Put the seam on the nearer physical side; coplanar neighbours have
     // a stable ID tie-break rather than a doubled outline.
     float order=dot(nid-frontId,vec3(1.,.13,.017));
     float nearer=step(.0004,ahead-frontDepth);
     float tie=1.-step(.0004,abs(ahead-frontDepth));
     groupEdge=max(groupEdge,changed*max(nearer,tie*step(0.,order)));
    }
   }
   float line=max(smoothstep(.12,.58,cut),smoothstep(.055,.25,edge)*.84);
   if(usePhysical>.5)line=max(line,max(depthGain*physical,groupGain*groupEdge));
   col=mix(col,inkColor,line*strength);gl_FragColor=vec4(col,c.a);
   #include <colorspace_fragment>
  }`});
 const quad=new T.Mesh(new T.PlaneGeometry(2,2),mat);quad.frustumCulled=false;pass.add(quad);
 function checkedMaterial(m:T.Material){
  // Only ordinary opaque meshes whose ID pass represents their actual
  // rendered depth. The shared illustratedFill hook changes colour only.
  const map=m as T.MeshStandardMaterial;
  if(m.transparent||m.opacity!==1||m.alphaTest>0||m.alphaHash||!m.depthTest||!m.depthWrite||m.depthFunc!==T.LessEqualDepth||!m.colorWrite||
     m.polygonOffset||m.stencilWrite||(m.clippingPlanes?.length??0)>0||map.wireframe||map.displacementMap||(m as T.MeshPhysicalMaterial).transmission>0||
     (m.blending!==T.NormalBlending&&m.blending!==T.NoBlending)||
     m instanceof T.ShaderMaterial||m instanceof T.RawShaderMaterial||
     (m.onBeforeCompile!==T.Material.prototype.onBeforeCompile&&!m.userData.physicalPenColorOnly))
      throw Error('Physical pen requires ordinary opaque materials with unchanged vertex/depth behaviour');
 }
 function drawIds(){
  if(!idTarget||!options.group)return;
  const restore:{mesh:T.Mesh;material:T.Material|T.Material[]}[]=[];
  const clear=r.getClearColor(new T.Color()),alpha=r.getClearAlpha(),background=scene.background,priorTarget=r.getRenderTarget();
  try{
   scene.background=null;scene.traverseVisible(o=>{
    if(o instanceof T.Line||o instanceof T.Points||o instanceof T.Sprite)throw Error('Physical pen only supports opaque mesh surfaces');
    if(o instanceof T.Mesh){
     const old=o.material,ar=Array.isArray(old)?old:[old];for(const m of ar)if(m.visible)checkedMaterial(m);
     const id=options.group!(o);if(typeof id!=='string'||!id.length)throw Error('Missing semantic pen group');
     restore.push({mesh:o,material:old});const replace=(m:T.Material)=>m.visible?material(id,m.side):m;
     o.material=Array.isArray(old)?old.map(replace):replace(old);
    }
   });
   r.setClearColor(0,0);r.setRenderTarget(idTarget);r.clear(true,true,true);r.render(scene,camera);
  }finally{for(const m of restore)m.mesh.material=m.material;scene.background=background;r.setClearColor(clear,alpha);r.setRenderTarget(priorTarget);}
 }
 return {
  size(w:number,h:number){if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1)throw Error('Expected positive integer pen target size');target.setSize(w,h);idTarget?.setSize(w,h);mat.uniforms.texel.value.set(1/w,1/h)},
  render(){const cam=camera as T.PerspectiveCamera|T.OrthographicCamera;
   if(enhanced&&(!(cam instanceof T.PerspectiveCamera||cam instanceof T.OrthographicCamera)||!Number.isFinite(cam.near)||!Number.isFinite(cam.far)||cam.near<=0||cam.far<=cam.near||scene.overrideMaterial||r.capabilities.logarithmicDepthBuffer||r.capabilities.reversedDepthBuffer||r.getScissorTest()))throw Error('Physical pen requires standard camera/depth, no override material or scissor');
   mat.uniforms.clipRange.value.set(cam.near,cam.far);mat.uniforms.perspective.value=cam instanceof T.PerspectiveCamera?1:0;
   const prior=r.getRenderTarget(),auto=r.autoClear;
   try{if(enhanced)r.autoClear=true;
    r.setRenderTarget(target);if(enhanced)r.clear(true,true,true);r.render(scene,camera);drawIds();r.setRenderTarget(prior);r.autoClear=auto;r.render(pass,oc);
   }finally{r.setRenderTarget(prior);r.autoClear=auto;}
  },
  dispose(){target.dispose();idTarget?.dispose();for(const m of ids.values())m.dispose();mat.dispose();quad.geometry.dispose();}
 };
}
