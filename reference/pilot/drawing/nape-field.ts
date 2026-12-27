import * as T from 'three';
import {atlasField} from '../../../base/drawing/rest-field';
import field from '../profile/pilot-nape-field.json';
const s=T.MathUtils.smoothstep;
export function bindNape(g:T.BufferGeometry,skull:boolean){
 const p=g.getAttribute('position'),uv=g.getAttribute('uv'),col=g.getAttribute('color'),arr=new Float32Array(p.count);
 for(let i=0;i<p.count;i++){let x=Math.abs(p.getX(i)),y=p.getY(i),z=p.getZ(i);
 const skin=(skull?uv.getX(i)<190:col.getW(i)<.25);
 arr[i]=skin?s(y,1.400,1.416)*(1-s(y,1.514,1.542))*(1-s(z,.019,.05))*(1-s(x,.076,.087)):0;
 }
 g.setAttribute('restTone',new T.BufferAttribute(arr,1));}
export function napeProgram(m:T.ShaderMaterial){if(m.userData.hasNape)return;m.userData.hasNape=true;
 const A=atlasField(field),tex=new T.DataTexture(A.value,A.width,A.height,T.RedFormat,T.UnsignedByteType);
 tex.minFilter=tex.magFilter=T.LinearFilter;tex.generateMipmaps=false;tex.needsUpdate=true;
 m.uniforms.uNapeEnabled={value:1};m.uniforms.uNapeAtlas={value:tex};m.uniforms.uNapeRange={value:new T.Vector2(A.range[0],A.range[1])};
 m.uniforms.uNapeLo={value:new T.Vector3().fromArray(field.bounds[0])};m.uniforms.uNapeHi={value:new T.Vector3().fromArray(field.bounds[1])};
 m.uniforms.uNapeShape={value:new T.Vector3().fromArray(field.shape)};
 m.defaultAttributeValues={...m.defaultAttributeValues,restTone:[0]};
 m.vertexShader='attribute float restTone; varying float vRestTone; varying vec3 vRestXYZ;\n'+m.vertexShader.replace('vPaint = color;', 'vRestTone=restTone;vRestXYZ=position;vPaint = color;');
 m.fragmentShader=`varying float vRestTone;varying vec3 vRestXYZ;uniform sampler2D uNapeAtlas;uniform float uNapeEnabled;
 uniform vec2 uNapeRange;uniform vec3 uNapeLo,uNapeHi,uNapeShape;
 float pilotNape(vec3 q){vec3 p=clamp((q-uNapeLo)/(uNapeHi-uNapeLo),0.,1.)*(uNapeShape-1.);
 float i=min(floor(p.x),uNapeShape.x-2.);vec2 uv=(vec2(p.z,i*uNapeShape.y+p.y)+.5)/vec2(uNapeShape.z,uNapeShape.x*uNapeShape.y);
 return uNapeRange.x+uNapeRange.y*mix(texture2D(uNapeAtlas,uv).r,texture2D(uNapeAtlas,uv+vec2(0.,1./uNapeShape.x)).r,p.x-i);}
 `+m.fragmentShader.replace('gl_FragColor = vec4(c, 1.0);',
 `vec3 restPos=vec3(abs(vRestXYZ.x),vRestXYZ.yz);float shadowScore=pilotNape(restPos)+.16*dot(n,normalize(vec3(.3,.75,.50))-normalize(uKey));
 float darkMask=smoothstep(-.14,.14,shadowScore);
 vec3 restPig=mix(vec3(.960,.750,.643),vec3(.620,.375,.323),darkMask);
 c=mix(c,restPig*mix(vec3(1.),clamp(uKeyTint,vec3(.45),vec3(1.3)),.22),vRestTone*uNapeEnabled);gl_FragColor = vec4(c,1.0);`);m.needsUpdate=true;}
