// Reusable vertex-color toon lighting migrated from upstream Pilot under MIT.
import { Color, ShaderMaterial, type IUniform } from "three";
import { LAMPS, light } from "./light";
import { skinHeader,prepareVertex,positionExpr,normalExpr,shadowPosition,lightUniforms,colorFlags } from "../web/shader-host";

type RGB = readonly [number,number,number];
export type ToonPalette = {skin:RGB;clothLight:RGB;clothDark:RGB;gear:RGB;hair:RGB};
export const defaultToonPalette:ToonPalette={skin:[.93,.76,.73],clothLight:[.640,.620,.780],clothDark:[.50,.50,.62],gear:[.52,.52,.64],hair:[.60,.60,.74]};
const rgb=(p:RGB)=>"vec3("+p.map(v=>{if(!Number.isFinite(v)||v<0||v>4)throw Error("Bad tone component");return v.toFixed(6)}).join(",")+")";
export type ToonHooks={declarations?:string;beforePaint?:string;beforeOutput?:string};
/** The local role owns the paint functions and any optional diagnostic hooks. */
export const plainPaint=`
vec3 decorate(vec3 base,float kind,out float drawn){drawn=0.;return base;}
vec3 finish(vec3 c,vec3 base,float kind,float lit,vec3 n,vec3 v){return c;}
`;
export function toonLightUniforms(){return {...lightUniforms(),uAura:{value:new Color(0,0,0)},uKey:light.uKey,uKeyTint:light.uKeyTint,uAir:light.uAir,uDusk:light.uDusk};}
export function createToonMaterial(options:{paint?:string;header?:string;deform?:string;hooks?:ToonHooks;palette?:ToonPalette;uniforms?:Record<string,IUniform>}={}){
 return new ShaderMaterial({uniforms:{...toonLightUniforms(),...options.uniforms},lights:true,...colorFlags,vertexShader:toonVertex(options.header??"",options.deform??""),fragmentShader:toonFragment(options.paint??plainPaint,options.hooks,options.palette)});
}

export const toonVertex = (head: string, bend: string): string => `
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


export function toonFragment(paint: string, hooks: ToonHooks={}, palette: ToonPalette=defaultToonPalette): string {
    return `
#include <common>
#include <lights_pars_begin>
#ifdef USE_SHADOWMAP
#include <packing>
#endif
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
${hooks.declarations??""}
${paint}
void main() {
    ${hooks.beforePaint??""}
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
    vec3 shade = skin * ${rgb(palette.skin)} + cloth * mix(${rgb(palette.clothLight)}, ${rgb(palette.clothDark)}, dark) + gear * ${rgb(palette.gear)} + hair * ${rgb(palette.hair)};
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
    ${hooks.beforeOutput??""}
    gl_FragColor = vec4(c, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
}`;
}

