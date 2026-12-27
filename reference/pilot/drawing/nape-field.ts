import * as T from 'three';
import {restField} from '../../../base/drawing/rest-field';
import field from '../profile/pilot-nape-field.json';
const s=T.MathUtils.smoothstep,F=restField(field);
export function bindNape(g:T.BufferGeometry,skull:boolean){
 const p=g.getAttribute('position'),uv=g.getAttribute('uv'),col=g.getAttribute('color'),arr=new Float32Array(p.count*2);
 for(let i=0;i<p.count;i++){let x=Math.abs(p.getX(i)),y=p.getY(i),z=p.getZ(i);
 const skin=(skull?uv.getX(i)<190:col.getW(i)<.25);
 arr[i*2]=skin?s(y,1.400,1.416)*(1-s(y,1.514,1.542))*(1-s(z,.019,.05))*(1-s(x,.076,.087)):0;
 arr[i*2+1]=F(x,y,z);}
 g.setAttribute('restTone',new T.BufferAttribute(arr,2));}
export function napeProgram(m:T.ShaderMaterial){if(m.userData.hasNape)return;m.userData.hasNape=true;
 m.defaultAttributeValues={...m.defaultAttributeValues,restTone:[0,0]};
 m.vertexShader='attribute vec2 restTone; varying vec2 vRestTone;\n'+m.vertexShader.replace('vPaint = color;', 'vRestTone=restTone;vPaint = color;');
 m.fragmentShader='varying vec2 vRestTone;\n'+m.fragmentShader.replace('gl_FragColor = vec4(c, 1.0);',
 `float shadowScore=vRestTone.y+.16*dot(n,normalize(vec3(.3,.75,.50))-normalize(uKey));
 float darkMask=smoothstep(-.14,.14,shadowScore);
 vec3 restPig=mix(vec3(.960,.750,.643),vec3(.620,.375,.323),darkMask);
 c=mix(c,restPig*mix(vec3(1.),clamp(uKeyTint,vec3(.45),vec3(1.3)),.22),vRestTone.x);gl_FragColor = vec4(c,1.0);`);m.needsUpdate=true;}
