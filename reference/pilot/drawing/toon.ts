import {makeInkStrokes} from "../../../base/drawing/ink-strokes";
import strokePoses from "../profile/pilot-ink-strokes.json";
import boundaryGrid from "../profile/pilot-hair-boundary.json";
import {makeStrandGuide} from "../../../base/drawing/strand-guide";
import groomStations from "../profile/pilot-comb.json";
import {PILOT_PROJECTION} from "../profile/pilot-projection";
import { makeTurnLattice, type TurnLattice } from "../../../base/drawing/turn-lattice";
import hairTurnSpec from "../profile/pilot-hair-turn.json";
import turnSpec from "../profile/pilot-turn.json";
import { lowerContourGLSL } from "../../../base/drawing/face-projection";
import { inkHeader, skinHeader, prepareVertex, positionExpr, normalExpr, shadowPosition, colorFlags, lightUniforms } from "./shader-host";
import { AlwaysStencilFunc, NotEqualStencilFunc, KeepStencilOp, ReplaceStencilOp, BackSide, Color, Material, Mesh, OrthographicCamera, PerspectiveCamera, ShaderMaterial, SkinnedMesh, Texture, Vector3 } from "three";
import { LAMPS, light } from "../../../base/drawing/light";
import { facePaintGLSL, Face, Features } from "./face";
import { BEND } from "./paint/hair";

/**
 * How she is painted: flat colour, one tone of shade with a clear edge, and a dark outline, as in the drawings.
 *
 * Her model carries it in its vertex colours. RGB is the paint, in linear light. Alpha is `tone(kind, open)`: what the thing is made of, and how open to the
 * light it lies. Finer drawing (seams, prints, highlights) comes from the part's own file in `paint/`.
 */
import {SKIN,CLOTH,GEAR,HAIR,tone} from "../../../base/drawing/paint-kinds";
export {SKIN,CLOTH,GEAR,HAIR,tone};

type Light = {
    /** Light the whole of her gives off, such as from a shield. */
    uAura: { value: Color };
    uKey: typeof light.uKey; uKeyTint: typeof light.uKeyTint; uAir: typeof light.uAir; uDusk: typeof light.uDusk;
};
export type Paint = Light & { uMap: { value: Texture }; uSide:Features["uSide"];uAhead:Features["uAhead"] };
export type FacePaint = Light & Features & { uNearDrawing: Face["nearDrawing"]; uFarDrawing: Face["farDrawing"]; uFaceProjection: { value: number }; uAcross: Face["across"] };

import {makeSurfaceEyes} from "../../../base/drawing/view-eye";
import eyeFrames from "../profile/pilot-eye-ink.json";
import { LIFT } from "../model/head";
import formProfile from "../profile/pilot-form.json";
import {pilotEyeStyle} from "../profile/pilot-eye-style";
export const pilotDrawing={combBands:formProfile.hair.combBands,strokePoses,boundaryGrid,groomStations,eyeSupport:{width:15.,height:23.,reach:10.5,depth:14.},inkStyle:pilotEyeStyle,faceGrid:turnSpec,hairGrid:hairTurnSpec,eyes:eyeFrames,projection:PILOT_PROJECTION,eyeWindow:[1464,1527],brow:{scalp:[1533,1587],forehead:[1512,1540],slope:[.23,.26],fringeShadow:.42,templeCenter:[64,1534],templeRadius:[28,74],templeInset:6.},groom:{x:[34,71],y:[1.530,1.590],tipLift:[7,8],sweep:.76,recede:.74,minimumClearance:4.,follow:1.35},nose:{tipY:1464,tipHalfWidth:10.3,tipHalfHeight:14.1,turnExtension:14}};
export type DrawingInputs=typeof pilotDrawing;
export function makeDrawingMaterials(rig:Face, profile:DrawingInputs){
const {uSide:SIDE,uAhead:AHEAD,uMiddle:MIDDLE}=rig.uniforms;
const ACROSS=rig.across,TURNED=rig.turned,FACE_TURN=rig.projection;
if(JSON.stringify(profile.faceGrid.angles)!==JSON.stringify(profile.hairGrid.angles))throw Error("Flesh and hair must share signed yaw keys.");
const measuredEyes=makeSurfaceEyes(profile.eyes),fitted=makeTurnLattice(profile.faceGrid),hairFitted=makeTurnLattice(profile.hairGrid);
const boundary=makeTurnLattice(profile.boundaryGrid);
const pens=makeInkStrokes(profile.strokePoses,[0,2,1]);
const comb=makeStrandGuide(profile.groomStations);
const uGroomID={value:0},uSemantic={value:0},uBrowProbe={value:0},uFringeShade={value:profile.brow.fringeShadow},uBrowRepair={value:1};
const FACE=facePaintGLSL(profile.projection,profile.eyeWindow,profile.inkStyle);
const nose=profile.nose, brow=profile.brow, groom=profile.groom;const G=(x:number)=>x.toFixed(5);
const otherGrid=hairFitted.glsl.replaceAll("fittedTurn","fittedHair").replaceAll("uTurnGrid","uHairGrid").replaceAll("uTurnGain","uHairGain").replace("uniform vec4 uLatticeTurn;uniform vec2 uTurnBasis;","");
const scalpGrid=fitted.glsl.replaceAll("fittedTurn","fittedScalp").replaceAll("uTurnGrid","uScalpGrid").replaceAll("uTurnGain","uScalpGain").replace("uniform vec4 uLatticeTurn;uniform vec2 uTurnBasis;","");
const edgeGrid=boundary.glsl.replaceAll("fittedTurn","fittedEdge").replaceAll("uTurnGrid","uEdgeGrid").replaceAll("uTurnGain","uEdgeGain").replace("uniform vec4 uLatticeTurn;uniform vec2 uTurnBasis;","");
const scalpBindings={uEdgeGrid:boundary.uniforms.uTurnGrid,uEdgeGain:boundary.influence,...comb.uniforms,uScalpGrid:fitted.uniforms.uTurnGrid,uScalpGain:fitted.influence};
const combHeader=`uniform vec4 uTuftTips[${comb.n}];uniform vec4 uTuftEdges[${comb.n}];uniform vec2 uTuftRoots[${comb.n}];uniform vec4 uSideLocks;`;
const paired={uFarPivot:measuredEyes.uniforms.uFarIris,...fitted.uniforms,uHairGrid:hairFitted.uniforms.uTurnGrid,uHairGain:hairFitted.influence};
const SUPPORT_HEADER="uniform vec4 uFarPivot;";
const FLESH_BEND=`vec2 physicalSpot=restSkin(uv,position);float posterior=frontShell(position.z);
// Allow the lateral temple to sit inside the shell without transferring the
// eye or brow to a hair displacement field. This is a broad, smooth volume,
// not a hole, a depth-buffer offset, or a mask under the brow.
float hemi=sign(physicalSpot.x),expose=smoothstep(.025,.29,hemi*sign(uTurnBasis.x)*uTurnBasis.y)*(1.-smoothstep(.48,.91,uTurnBasis.y));
float templeUV=length((vec2(abs(physicalSpot.x),physicalSpot.y)-vec2(${brow.templeCenter.map(G)}))/vec2(${brow.templeRadius.map(G)}));
float templeInset=(1.-smoothstep(.24,1.12,templeUV))*expose*uBrowRepair*posterior;
at.xyz-=uTurnGain*uFaceProjection*templeInset*${G(brow.templeInset)}*(hemi*.45*uAcross+.89*uAhead);
at.xyz+=uAhead*uFaceProjection*uTurnGain*${nose.turnExtension.toFixed(4)}*smoothstep(.14,.53,abs(uSide))*(1.-smoothstep(.61,.85,abs(uSide)))*exp(-dot(vec2(uv.x,(uv.y-${nose.tipY.toFixed(4)}))/vec2(${nose.tipHalfWidth.toFixed(4)},${nose.tipHalfHeight.toFixed(4)}),vec2(uv.x,(uv.y-${nose.tipY.toFixed(4)}))/vec2(${nose.tipHalfWidth.toFixed(4)},${nose.tipHalfHeight.toFixed(4)})));float skinWeight=(1.-smoothstep(1515.,1598.,physicalSpot.y))*posterior;
 at.xyz+=(uv.x>200.?0.:1.)*uFaceProjection*skinWeight*fittedTurn(at.xyz,uMiddle,uAcross,uAhead);
 // The far aperture needs an actual opaque skin surface beyond its colored
 // iris. Give the lateral upper cheek a small oblique silhouette correction.
 vec3 supportR=normalize(uAcross)*uTurnBasis.x-normalize(uAhead)*uTurnBasis.y, supportU=normalize(cross(uAhead,uAcross));
 vec3 supportP=(at.xyz-uMiddle)/max(.00001,length(uAhead));
 float sdy=(dot(supportP,supportU)-uFarPivot.y)/${G(profile.eyeSupport.height)}, sdx=(dot(supportP,supportR)-uFarPivot.x)/${G(profile.eyeSupport.width)};
 float ss=smoothstep(.25,.61,uTurnBasis.y)*(1.-smoothstep(.775,.878,uTurnBasis.y))*smoothstep(.05,.75,-sign(uTurnBasis.x)*uv.x/21.);
 float local=exp(-sdy*sdy)*(1.-smoothstep(-.23,.85,sdx))*smoothstep(-2.8,-1.4,sdx)*float(abs(uv.x)<160.);
 at.xyz-=supportR*length(uAhead)*${G(profile.eyeSupport.reach)}*ss*local*uFaceProjection*uTurnGain;`;
// Lift only the connected near-temple fringe ends from the upper lid. Far
// tips and ear locks retain their length; normals and fill share the same path.
const TEMPLE_GROOM=`float stripe=mod(floor(uv.x/10.),5.);float temple=abs(mod(uv.x,10.)-5.)*100.;
float fringe=1.-step(.25,abs(stripe-1.));float signedSide=sign(mod(uv.x,10.)-5.);
float sideWeight=mix(.26,1.,smoothstep(-.22,.45,signedSide*uSide));
float freeEnd=(1.-smoothstep(${G(groom.y[0])},${G(groom.y[1])},uv.y))*smoothstep(${G(groom.x[0])},${G(groom.x[1])},temple);
float tipLift=uTurnGain*uFaceProjection*freeEnd*fringe*sideWeight*(${G(groom.tipLift[0])}+${G(groom.tipLift[1])}*smoothstep(.18,.65,abs(uSide)));
at.xyz+=normalize(cross(uAhead,uAcross))*length(uAhead)*tipLift+(uAcross*signedSide*${G(groom.sweep)}-uAhead*abs(uSide)*${G(groom.recede)})*tipLift;`;
// Hair/skin masks show that the temple *lock* already covers the relevant
// pixels in projection. Prevent real surface penetration by moving that lock
// in its own outward rest-head normal by the relative fitted displacements.
const WRAP_LOCK=`float pin=1.-step(.25,abs(mod(floor(uv.x/10.),5.)-2.));
float band=smoothstep(1.445,1.500,uv.y)*(1.-smoothstep(1.605,1.675,uv.y));
vec3 axisR=normalize(uAcross),axisF=normalize(uAhead);
float sx=sign(dot(at.xyz-uMiddle,axisR));vec3 nLock=normalize(.84*sx*axisR+.54*axisF);
vec3 hairMotion=fittedTurn(at.xyz,uMiddle,uAcross,uAhead),skinMotion=fittedScalp(at.xyz,uMiddle,uAcross,uAhead);
float envelope=max(0.,dot(skinMotion-hairMotion,nLock))*${G(groom.follow)} + ${G(groom.minimumClearance)}*length(uAhead)*smoothstep(.01,.32,uTurnBasis.y);
at.xyz+=nLock*envelope*pin*band*uFaceProjection*uTurnGain;`;
const FIT_BEND=`float leafID=floor(uv.x/100.);float orientedID=uTurnBasis.x>=0.?leafID:${G(comb.n+1)}-leafID;
 float farBlades=float(leafID>=1.&&leafID<=${G(comb.n)})*(1.-smoothstep(3.,5.5,orientedID))*smoothstep(.12,.60,uTurnBasis.y);
 vec3 fu=normalize(cross(uAhead,uAcross))*length(uAhead),centreWarp=fittedTurn(at.xyz,uMiddle,uAcross,uAhead);
 vec3 softWarp=.36*centreWarp+.32*(fittedTurn(at.xyz+16.*fu,uMiddle,uAcross,uAhead)+fittedTurn(at.xyz-16.*fu,uMiddle,uAcross,uAhead));
 at.xyz+=uFaceProjection*mix(centreWarp,softWarp,farBlades);
 vec2 dLeaf=vec2(0.);
 if(leafID>=1.&&leafID<=${G(comb.n)}){vec4 m=uTuftTips[int(leafID)-1];
 float grow=smoothstep(-.04,.48,vPaint.b*50.);
 float h=uv.y;float endWeight=1.-smoothstep(1.533,1.576,h), ridgeWeight=exp(-pow((h-1.572)/.023,2.));
 vec2 traced=endWeight*m.xy+ridgeWeight*m.zw;
 vec2 loft=mix(m.xy,m.zw,smoothstep(1.519,1.574,h))*(1.-smoothstep(1.574,1.645,h));
 dLeaf=mix(traced,loft,farBlades*.9)*mix(.06,1.,grow); }
 else if(abs(stripe-2.)<.2){float nearLock=.5+.5*sign(dot(at.xyz-uMiddle,uAcross)*uTurnBasis.x);
 vec3 facing=normalize(uAhead)*abs(uTurnBasis.x)+normalize(uAcross)*sign(uTurnBasis.x)*uTurnBasis.y;
 float retreat=(1.-nearLock)*smoothstep(.25,.63,uTurnBasis.y)*(1.-smoothstep(.80,.90,uTurnBasis.y))*exp(-pow((uv.y-1.511)/.044,2.));
 at.xyz-=facing*length(uAhead)*${G(profile.eyeSupport.depth)}*retreat*uFaceProjection;
 dLeaf=mix(uSideLocks.xy,uSideLocks.zw,nearLock)*smoothstep(1.30,1.40,uv.y)*(1.-smoothstep(1.518,1.62,uv.y));}
 vec3 pr=normalize(uAcross)*uTurnBasis.x-normalize(uAhead)*uTurnBasis.y,pu=normalize(cross(uAhead,uAcross));
 at.xyz+=uFaceProjection*uTurnGain*uLatticeTurn.w*length(uAhead)*(pr*dLeaf.x+pu*dLeaf.y);
 float edgePart=1.-step(.25,min(abs(stripe-1.),abs(stripe-2.)));
 vec3 e0=fittedEdge(at.xyz,uMiddle,uAcross,uAhead),e1=.30*e0+.35*(fittedEdge(at.xyz+13.*fu,uMiddle,uAcross,uAhead)+fittedEdge(at.xyz-13.*fu,uMiddle,uAcross,uAhead));
 at.xyz+=edgePart*uFaceProjection*mix(e0,e1,farBlades);
 if(leafID>=1.&&leafID<=${G(comb.n)}){
    vec4 pair=uTuftEdges[int(leafID)-1];float side=clamp(vPaint.r*50.*sign(uTurnBasis.x),-1.,1.),v=dot(at.xyz-uMiddle,pu)/length(uAhead);
    vec2 rootEdge=uTuftRoots[int(leafID)-1];vec2 midBand=vec2(${profile.combBands.middle.map(G)}),tipBand=vec2(${profile.combBands.tip.map(G)}),rootBand=vec2(${profile.combBands.shoulder.map(G)});
    // Interpolate the displacement along the leaf, not the sum of isolated
    // bumps. The planted contour and pointed endpoint are stationary; two
    // neighbouring upper edges share their rest-boundary correction.
    // Independent edge handles are legitimate above the tip, not at the
    // common terminal vertex. Reunite both rails by actual strip progress;
    // height alone can split a pointed, oblique solid into a blunt chisel.
    float finalWidth=1.-smoothstep(.70,.995,vPaint.b*50.);
    float lr=.5+.5*side*finalWidth,rt=mix(rootEdge.x,rootEdge.y,lr),md=mix(pair.x,pair.y,lr),tp=mix(pair.z,pair.w,lr);
    float fit=mix(tp,md,smoothstep(tipBand.x,midBand.x,v));fit=mix(fit,rt,smoothstep(midBand.x,rootBand.x,v));
    fit*=smoothstep(tipBand.y,tipBand.x,v)*(1.-smoothstep(rootBand.x,rootBand.y,v));
    at.xyz+=uFaceProjection*uTurnGain*uLatticeTurn.w*length(uAhead)*pr*fit;
 }`;
function lit(): Light { return { ...lightUniforms(), uAura: { value: new Color(0, 0, 0) }, uKey: light.uKey, uKeyTint: light.uKeyTint, uAir: light.uAir, uDusk: light.uDusk }; }

/** `bend` is GLSL that may still move `at`. */
const vertex = (head: string, bend: string): string => `
#include <common>
${skinHeader}
#include <lights_pars_begin>
#include <shadowmap_pars_vertex>
${LAMPS}
varying vec4 vPaint;
varying vec2 vArt;
varying vec3 vN;
varying vec3 vWorld;
varying vec3 vLamp;
${head}
void main() {
    vPaint = color; vArt = uv;
    ${prepareVertex}
    vec4 at = modelMatrix * vec4(${positionExpr}, 1.0);
    ${bend}
    vWorld = at.xyz;
    vN = normalize((modelMatrix * vec4(${normalExpr}, 0.0)).xyz);
    vec3 transformedNormal = normalize((viewMatrix * vec4(vN, 0.0)).xyz);
    vec4 mvPosition = viewMatrix * at;
    vLamp = lamplight(mvPosition.xyz, transformedNormal);
    gl_Position = projectionMatrix * mvPosition;
    ${shadowPosition}
    #include <shadowmap_vertex>
}`;

/**
 * A part's own drawing. `paint` is GLSL with two functions, both in linear light:
 *   vec3 decorate(vec3 base, float kind, out float drawn)   lays seams and prints over the vertex colours before they are lit; `drawn` is how much of the spot is print
 *   vec3 finish(vec3 c, vec3 base, float kind, float lit, vec3 n, vec3 v)   adds highlights afterwards
 * They may read `vArt` (the uv; u below -0.5 means a plain spot), `vWorld`, `uMap` (the part's sheet) and set `gBright` (how far a spot may shine past white).
 */
function toon(paint: string, sheet: Texture, bend = ""): ShaderMaterial<Paint> {
    const extra=bend ? {...hairFitted.uniforms,...scalpBindings} : {};
    const hdr = "uniform float uSide;\nuniform vec3 uAhead;"+(bend ? "uniform vec3 uMiddle;uniform vec3 uAcross;uniform float uFaceProjection;"+hairFitted.glsl+scalpGrid+edgeGrid+combHeader:"");
    return new ShaderMaterial({ uniforms: { ...lit(), ...extra, uMiddle:MIDDLE,uAcross:ACROSS,uFaceProjection:FACE_TURN, uGroomID, uMap: { value: sheet }, uSide: SIDE, uAhead: AHEAD }, lights: true, ...colorFlags, vertexShader: vertex(hdr, bend+(bend?TEMPLE_GROOM+WRAP_LOCK+FIT_BEND:"")), fragmentShader: fragment("uniform sampler2D uMap;\n" + paint,false,!!bend) });
}

/**
 * From the front her face is drawn almost flat, so that the far eye keeps its width when she turns. A real face as flat as that would hide the eye in profile,
 * so as she is seen from the side the cheek toward the viewer is pressed back to where the side drawing has it. `cheek` says by how many millimetres, for a
 * point in the world and its place on her face in millimetres.
 */
const CHEEK = `
${fitted.glsl}
uniform float uSide;
uniform vec3 uAhead;
uniform vec3 uMiddle;
uniform vec3 uAcross;
uniform float uFaceProjection,uBrowRepair,uFrozenGeometry;
// Paint coordinates deliberately jump on the back of the skull. Geometry
// must NOT read that atlas branch: take continuous rest-space coordinates.
vec2 restSkin(vec2 art,vec3 rest){return art.x>200.?art:vec2(rest.x,rest.y-${G(LIFT)})*1000.;}
float frontShell(float z){return smoothstep(-.072,.016,z);}
float cheek(vec3 at, vec2 spot) {
    if (uSide == 0.0 || spot.y < 1424.0 || spot.y > 1640.0 || abs(spot.x) > 90.0) { return 0.0; }
    // Only the near cheek at first. Close to true profile the far one goes with it, or a strip of it would show past her nose.
    float x = spot.x * sign(uSide), part = abs(uSide) * (x < 0.0 ? smoothstep(0.86, 1.0, abs(uSide)) : 1.0);
    x = abs(x);
    // How far forward the side drawing has the eye, and lower down the corner of the mouth.
    float o = x - 19.4, m = x - 14.0, eye = 70.8 - (o < 0.0 ? 1.6 * o : 0.356 * o + 0.0089 * o * o), mouth = 68.7 - (m < 0.0 ? 0.98 * m : 0.45 * m + 0.0080 * m * m) + 2.0 * max(0.0, 6.0 - x);
    // Above the brows her forehead comes forward again.
    float most = mix(mouth, eye, smoothstep(1438.0, 1462.0, spot.y)) + mix(1.1 * max(0.0, spot.y - 1516.0), ${G(brow.slope[0])}*max(0.0,spot.y-${G(brow.forehead[0])})+${G(brow.slope[1])}*max(0.0,spot.y-${G(brow.forehead[1])}), uFaceProjection*uBrowRepair), ahead = dot(at - uMiddle, uAhead) / dot(uAhead, uAhead) - 6.0;
    return (1.-smoothstep(1565.,1640.,spot.y))*part * max(0.0, ahead - most) * smoothstep(1424.0, 1431.0, spot.y);
}
${lowerContourGLSL(profile.projection)}
/** Her far ear draws in to her head: from below its lobe would show under her jaw like a bump on it. */
float tuck(vec3 at, vec2 spot) {
    return uFrozenGeometry<.5 && spot.x > 200.0 && spot.x < 400. && spot.y > 1400.0 ? 0.35 * (1.-smoothstep(-.80,-.70,dot(normalize(at-uMiddle),normalize(cameraPosition-uMiddle)))) : 0.0;
}`;

/** Paint for her face, whose features the shader draws. */
function toonFace(face: Face): ShaderMaterial<FacePaint> {
    return new ShaderMaterial({
        uniforms: { ...lit(), ...paired, ...pens.uniforms, ...measuredEyes.uniforms,uSemantic,uBrowProbe,uFringeShade,uBrowRepair,uFrozenGeometry:rig.staticStudy,uSmile:rig.smile,uStaticStudy:rig.staticStudy, uNearDrawing: face.nearDrawing, uFarDrawing: face.farDrawing, uFaceProjection: FACE_TURN, uAcross: ACROSS, uCurve: face.uniforms.uCurve, uSlant: face.uniforms.uSlant, uClosed: face.uniforms.uClosed, uSide: face.uniforms.uSide, uAhead: face.uniforms.uAhead, uMiddle: face.uniforms.uMiddle, uBehind: face.uniforms.uBehind }, lights: true, ...colorFlags,
        vertexShader: vertex(CHEEK+otherGrid+SUPPORT_HEADER, "at.xyz -= uAhead * cheek(at.xyz, restSkin(uv,position))*frontShell(position.z); at.xyz += jawContour(at.xyz,restSkin(uv,position))*frontShell(position.z); at.xyz = mix(at.xyz, uMiddle, tuck(at.xyz, uv));"+FLESH_BEND),
        fragmentShader: fragment(FACE + `
uniform float uBrowProbe,uFringeShade;float gDrawn;
vec3 decorate(vec3 base, float kind, out float drawn) { vec3 c = drawFace(base, vArt, drawn); gDrawn = drawn; return c; }
vec3 finish(vec3 c, vec3 base, float kind, float lit, vec3 n, vec3 v) {
    // The shade under her jaw and beside her fringe, as models/head.ts painted it into the tone, with a clear edge. Eyes and brows stay clear of it.
    if(vArt.x>420.)return vec3(.047,.057,.104);
    float under = (0.80 - 4.0 * vPaint.a) / 0.03;
    // Flat colour: neither being lit a little less nor the rim of light may draw a faint edge across her cheek.
    c = c * (1.0 + (1.0 - lit) * vec3(0.14, 0.31, 0.34)) - base * (0.02 + 0.06 * lit) * smoothstep(0.60, 0.80, 1.0 - max(0.0, dot(n, v)));
    return c * mix(vec3(1.0), vec3(0.80, 0.65, 0.65), (1.0 - gDrawn) * mix(1.,uFringeShade,smoothstep(1472.,1490.,vArt.y)*(1.-step(1700.,vArt.y)))*clamp((under - 0.5) / max(fwidth(under), 1.0e-4) + 0.5, 0.0, 1.0));
}`,true),
    });
}

function fragment(paint: string,faceIDs=false,groomIDs=false): string {
    return `
#include <common>
#include <lights_pars_begin>
#include <shadowmap_pars_fragment>
#include <shadowmask_pars_fragment>
uniform vec3 uAura;
uniform vec3 uKey;
uniform vec3 uKeyTint;
uniform vec3 uAir;
uniform vec3 uDusk;
varying vec4 vPaint;
varying vec2 vArt;
varying vec3 vN;
varying vec3 vWorld;
varying vec3 vLamp;
/** How far a spot may shine past the limit below: the whites of her eyes a little, the lights in them a lot. */
float gBright;
${groomIDs?'uniform float uGroomID;':''}
${paint}
void main() {
    ${groomIDs?"if(uGroomID>2.5){gl_FragColor=vec4(clamp(floor(vArt.x/100.)/8.,0.,1.),mod(floor(vArt.x/10.),5.)/5.,clamp((vArt.y-1.40)*2.,0.,1.),1.);return;}if(uGroomID>1.5){float z=clamp(fract(-(viewMatrix*vec4(vWorld,1.)).z)*65535.,0.,65534.);gl_FragColor=vec4(floor(z/256.)/255.,mod(floor(z),256.)/255.,0.,1.);return;}if(uGroomID>.5){gl_FragColor=vec4((mod(floor(vArt.x/10.),10.)+.5)/10.,(mod(vArt.x,10.)-3.)/4.,(vArt.y-1.45)*4.,1.);return;}":""}
    float code = clamp(vPaint.a, 0.0, 0.999) * 4.0, kind = floor(code), open = code - kind;
    float skin = step(kind, 0.5), gear = step(1.5, kind) * step(kind, 2.5), hair = step(2.5, kind), cloth = 1.0 - skin - gear - hair;
    float drawn;
    gBright = 0.0;
    vec3 paint = decorate(vPaint.rgb, kind, drawn), n = normalize(vN), v = normalize(cameraPosition - vWorld);
    // One tone of shade. The world's shadows join it instead of darkening it twice.
    float turned = dot(n, uKey) * 0.5 + 0.5 + (open - 0.5) * mix(0.9, 0.45, cloth);
    // Where things lie close together the model is painted less open (\`models/shade.ts\`): that shade stays, whichever way the light falls.
    float deep = smoothstep(0.50, 0.08, open);
    float lit = smoothstep(mix(0.47, 0.495, cloth), mix(0.57, 0.525, cloth), turned) * mix(1.0, smoothstep(0.15, 0.85, getShadowMask()), mix(0.75, 0.90, cloth));
    lit *= 1.0 - 0.75 * deep * cloth;
    // White cloth is shaded in lavender, black things in deep blue.
    float dark = smoothstep(0.30, 0.10, dot(paint, vec3(0.2126, 0.7152, 0.0722)));
    // Her face, painted with the most open tone, is lit from wherever it is seen.
    lit = mix(lit, max(lit, 0.92), skin * step(0.76, open));
    vec3 shade = skin * vec3(0.93, 0.76, 0.73) + cloth * mix(vec3(0.640, 0.620, 0.780), vec3(0.50, 0.50, 0.62), dark) + gear * vec3(0.52, 0.52, 0.64) + hair * vec3(0.60, 0.60, 0.74);
    // Painted eyes and lips stay clear when her face turns from the light.
    shade = mix(shade, vec3(0.97, 0.93, 0.94), skin * drawn * 0.8);
    // Shaded cloth is lighter where it faces the viewer and darker round the sides, so that it never goes flat.
    shade *= mix(1.0, mix(0.90, 1.12, smoothstep(0.45, 0.90, dot(n, v))), cloth);
    shade *= 0.92 + 0.12 * n.y;
    vec3 c = paint * mix(shade, uKeyTint, lit) * mix(vec3(1.0), mix(vec3(1.14, 1.17, 1.19), vec3(1.24, 1.22, 1.24), step(0.76, open)), skin * (1.0 - 0.7 * drawn));
    // Shade between things that touch: warm and faint on skin.
    c *= mix(vec3(1.0), cloth * vec3(0.66, 0.64, 0.74) + skin * vec3(0.90, 0.80, 0.77) + gear * vec3(0.66, 0.66, 0.72) + hair * vec3(0.80, 0.80, 0.86), deep);
    float facing = max(0.0, dot(n, v)), edge = smoothstep(0.60, 0.80, 1.0 - facing);
    // A thin rim of light keeps black things clear of a dark room.
    c += (paint * (0.10 + 0.30 * lit) + vec3(0.020, 0.024, 0.036) * dark) * edge * (1.0 - 0.80 * skin);
    // Hard things catch a crisp band of light.
    float shine = dot(n, normalize(v + uKey));
    c += gear * (paint * 0.9 + 0.035) * smoothstep(0.90, 0.95, shine) * (0.35 + 0.65 * lit);
    c = finish(c, paint, kind, lit, n, v);
    // The room's own light. Her skin takes on less of it and stays warm.
    vec3 air = mix(uDusk, uAir, lit);
    c *= mix(air, mix(vec3(1.0), vec3(1.05, 1.0, 0.95) * dot(air, vec3(0.333)), 0.6), skin);
    // Paint stays below the brightness where things start to glow (a bloom pass from 0.92 up).
    float most = mix(0.87, 0.88, skin);
    c *= most / max(most, dot(c, vec3(0.2126, 0.7152, 0.0722)));
    // Coloured light tints white cloth; it never pushes it past white, where it would start to glow.
    float ceiling_ = max(0.93, max(c.r, max(c.g, c.b)));
    c += paint * vLamp * (0.22 + 0.75 * edge) + uAura * (0.30 + 0.70 * edge) * mix(vec3(1.0), paint, 0.5);
    c *= min(1.0, ceiling_ / max(0.001, max(c.r, max(c.g, c.b))));
    // No light may push her skin over that brightness.
    c *= mix(1.0, 0.89 / max(0.89, dot(c, vec3(0.2126, 0.7152, 0.0722))), skin);
    c *= 1.0 + gBright;
    ${faceIDs?"if(uBrowProbe>3.5){gl_FragColor=vArt.x>200.&&vArt.x<400.&&vArt.y>1400.&&vArt.y<1580.?vec4(0.,1.,1.,1.):vec4(1.,0.,0.,1.);return;}if(uBrowProbe>2.5){float z=clamp(fract(-(viewMatrix*vec4(vWorld,1.)).z)*65535.,0.,65534.);gl_FragColor=vec4(floor(z/256.)/255.,mod(floor(z),256.)/255.,0.,1.);return;}if(uBrowProbe>1.5){gl_FragColor=vec4(clamp(.5+vArt.x/240.,0.,1.),clamp((vArt.y-1400.)/300.,0.,1.),clamp(.25+dot(vWorld-uMiddle,normalize(uAhead))/length(uAhead)/220.,0.,1.),1.);return;}if(uBrowProbe>.5){vec3 gn=normalize(cross(dFdx(vWorld),dFdy(vWorld)));vec3 a=normalize(uAcross),f=normalize(uAhead),u=normalize(cross(f,a));vec3 g=vec3(dot(gn,a),dot(gn,u),dot(gn,f));float l=clamp(.55+.42*dot(g,normalize(vec3(-.65,.42,.70))),0.,1.);gl_FragColor=vec4(vec3(l),1.);return;}if(uSemantic>.5){gl_FragColor=eyeIDs.y>.5?vec4(0.,0.,1.,1.):eyeIDs.x>.5?vec4(0.,1.,0.,1.):vec4(1.,0.,0.,1.);return;}":""}
    gl_FragColor = vec4(c, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
}`;
}

/** The outline: the model's back, swollen a little and painted nearly black, warmer round skin. */
const inkOf = (face: number, bend = "", outerRim=false) => new ShaderMaterial({
    uniforms: { ...(face>0.5?paired:bend?{...hairFitted.uniforms,...scalpBindings}:fitted.uniforms), uBrowRepair,uFrozenGeometry:rig.staticStudy,uPixel: light.uPixel, uTurned: TURNED, uSide: SIDE, uAhead: AHEAD, uMiddle: MIDDLE, uAcross: ACROSS, uFaceProjection: FACE_TURN, uFace: { value: face } }, side: BackSide, ...colorFlags,
    vertexShader: `
${inkHeader}
${bend?CHEEK.replace(fitted.glsl,hairFitted.glsl+scalpGrid+edgeGrid+combHeader):CHEEK+(face>.5?otherGrid+SUPPORT_HEADER:"")}
uniform float uPixel;
uniform float uTurned;
uniform float uFace;
varying vec4 vPaint;
varying float vShown;
void main() {
    vPaint = color;
    ${prepareVertex}
    vec4 at = modelMatrix * vec4(${positionExpr}, 1.0);
    ${bend}
    vec3 n = normalize((modelMatrix * vec4(${normalExpr}, 0.0)).xyz);
    float far = distance(cameraPosition, at.xyz);
    vShown = 1.0;
    if (uFace > 0.5) {
        // Nose and lips, known by their place on her face in millimetres, have a line only when she is seen from the side: from the front one that comes and
        // goes there reads as dirt. The tip of her nose gets it first, bridge and lips when she is nearly in profile.
        float nose = smoothstep(1420.0, 1425.0, uv.y) * smoothstep(1487.0, 1480.0, uv.y) * smoothstep(20.0, 15.0, abs(uv.x)), tip = smoothstep(17.0, 7.0, abs(uv.y - 1460.0));
        // The exposed silhouette eventually draws the nose; defer a floating
        // internal inverted-hull stroke during the transition.
        float noseTurn=mix(uTurned,smoothstep(0.56,0.92,uTurned),uFaceProjection);
        vShown = mix(1.0, smoothstep(mix(0.80, 0.22, tip), mix(1.0, 0.42, tip), noseTurn), nose);
        // The middle of the cheek toward the viewer needs none. It is pressed back, and from afar, where the outline is thick, that would come through as a
        // line under her eye. From well to the side the hollow beside her nose is part of it. The edge of her jaw keeps its line.
        float x = uv.x * sign(uSide), above = smoothstep(1410.0, 1413.0, uv.y - 0.6 * x), aside = abs(uSide);
        float hollow = smoothstep(6.0, 8.0, x) * smoothstep(1478.0, 1475.0, uv.y) * smoothstep(0.88, 0.97, aside), middle = smoothstep(13.0, 16.0, x) * smoothstep(1524.0, 1518.0, uv.y) * smoothstep(0.02, 0.15, aside);
        vShown *= 1.0 - smoothstep(66.0, 60.0, x) * above * max(hollow, middle);
        // Fixed, manufactured surfaces already occlude their own back faces.
        // Their ink must use the physical rim: the legacy view blend above is
        // defined from the directed drawing rig, whose yaw is intentionally
        // zero in both static study modes. Applying it to a real profile
        // erases the silhouette of the nose, lips and chin at every angle.
        ${outerRim?`vShown= (uFrozenGeometry>.5 && abs(uv.x)<70. && uv.y>1407. && uv.y<1524.)?1.:0.;`:''}
        // Where her ear grows out of her head it has none, in front and behind.
        if (uv.x > 200.0 && uv.x < 400. && uv.y > 1400.0) { float across = uv.x - 300.0; vShown *= across > -22.0 ? smoothstep(9.0, 4.0, across) : smoothstep(-53.0, -48.0, across); }
        if(uv.x>420.)vShown=0.; // shared undercoat has no free ink edge on top of the ear or curtain
        // The outline goes back with her cheeks, or it would stand out past them.
        at.xyz -= uAhead * cheek(at.xyz, restSkin(uv,position))*frontShell(position.z);
        at.xyz += jawContour(at.xyz,restSkin(uv,position))*frontShell(position.z);
        at.xyz = mix(at.xyz, uMiddle, tuck(at.xyz, uv));
    }
    ${face>.5?FLESH_BEND:bend?TEMPLE_GROOM+WRAP_LOCK+FIT_BEND:""}
    at.xyz += n * clamp(far * uPixel * 1.6, 0.0004, 0.006) * vShown;
    gl_Position = projectionMatrix * viewMatrix * at;
}`,
    fragmentShader: `
varying vec4 vPaint;
varying float vShown;
void main() {
    // The crease by her ear has none (skin open 0.845 to 0.90).
    if (vShown < 0.30 || (vPaint.a > 0.845 / 4.0 && vPaint.a < 0.90 / 4.0)) { discard; }
    float skin = step(vPaint.a, 0.2499);
    vec3 c = mix(vPaint.rgb * 0.06 + vec3(0.0040, 0.0045, 0.0085), vPaint.rgb * vec3(0.16, 0.07, 0.06) + vec3(0.030, 0.012, 0.012), skin);

    gl_FragColor = vec4(c, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
}`,
});
const ink = inkOf(0), faceInk = inkOf(1), hairInk = inkOf(0, BEND), outerInk=inkOf(1,"",true);
outerInk.stencilWrite=true;outerInk.stencilWriteMask=0;outerInk.stencilRef=1;outerInk.stencilFunc=NotEqualStencilFunc;
outerInk.stencilFail=outerInk.stencilZFail=outerInk.stencilZPass=KeepStencilOp;

/** Give a painted mesh its outline. */
function outline(mesh: Mesh,part:"face"|"hair"|"other"): Mesh {
    const drawnIn = part === "face" ? faceInk : part === "hair" ? hairInk : ink;
    let line: Mesh;
    if (mesh instanceof SkinnedMesh) {
        const skinned = new SkinnedMesh(mesh.geometry, drawnIn), bones = mesh.skeleton;
        if (bones === undefined) { throw new Error("a skinned mesh without a skeleton: " + mesh.name); }
        skinned.bind(bones, mesh.bindMatrix);
        line = skinned;
    } else {
        line = new Mesh(mesh.geometry, drawnIn);
    }
    line.name = mesh.name + " outline";
    line.position.copy(mesh.position);
    line.quaternion.copy(mesh.quaternion);
    line.scale.copy(mesh.scale);
    line.castShadow = false;
    line.receiveShadow = false;
    line.frustumCulled = false;
    if(part==="face"){
        const paint=mesh.material as Material;paint.stencilWrite=true;paint.stencilWriteMask=1;paint.stencilRef=1;paint.stencilFunc=AlwaysStencilFunc;
        paint.stencilFail=paint.stencilZFail=KeepStencilOp;paint.stencilZPass=ReplaceStencilOp;
        const rim=line.clone(false);rim.material=outerInk;rim.name="Physical outer facial stroke";rim.userData.physicalOuterRim=true;
        rim.position.set(0,0,0);rim.quaternion.identity();rim.scale.setScalar(1);rim.renderOrder=2;rim.visible=false;line.add(rim);
    }
    const parent = mesh.parent;
    if (parent !== undefined && parent !== null) { parent.add(line); }
    return line;
}

/** Paint and outline one mesh of hers. */
function dress(mesh: Mesh, paint: Material,part:"face"|"hair"|"other"="other"):Mesh {
    mesh.material = paint;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    return outline(mesh,part);
}

return {uGroomID,uSemantic,uBrowProbe,uFringeShade,uBrowRepair,toon,toonFace,dress,measuredEyes,fitted,hairFitted, setYaw:(signed:number)=>{pens.update(signed);comb.update(signed);boundary.setYaw(signed);fitted.setYaw(signed);hairFitted.setYaw(signed);measuredEyes.update(signed);},dispose:()=>{fitted.dispose();hairFitted.dispose();boundary.dispose();for(const m of [ink,faceInk,hairInk,outerInk])m.dispose();}};
}
 /** Once a frame: outlines the same width on any screen. */
export function updateToon(camera: PerspectiveCamera | OrthographicCamera,height=1080,centre=new Vector3()): void {
    const unit=camera instanceof OrthographicCamera
        ? (camera.top-camera.bottom)/(camera.zoom*Math.max(.001,camera.position.distanceTo(centre)))
        : 2*Math.tan(camera.fov*Math.PI/360);
    light.uPixel.value=unit/height;
}
