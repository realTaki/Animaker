import * as T from 'three';
import profile from '../profile/pilot-ear-brush.json';
import {chartPaint} from '../../../base/drawing/chart-strokes';
export const pilotEarBrush=chartPaint(profile.paths,profile.regions);
export function paintEarMaterial(m:T.ShaderMaterial){
  const N=256,b=new Uint8Array(N*N*4),ext=profile.extent;
  for(let j=0;j<N;j++)for(let i=0;i<N;i++){const c=pilotEarBrush(((i+.5)/N*2-1)*ext,((j+.5)/N*2-1)*ext),k=(j*N+i)*4;
  for(let q=0;q<3;q++)b[k+q]=Math.round((c[q]<=.04045?c[q]/12.92:Math.pow((c[q]+.055)/1.055,2.4))*255);b[k+3]=255;}
  const tex=new T.DataTexture(b,N,N);tex.magFilter=T.LinearFilter;tex.minFilter=T.LinearMipmapLinearFilter;tex.generateMipmaps=true;tex.needsUpdate=true;
  m.uniforms.uEarInk={value:tex};m.vertexShader='attribute vec2 earInkUV; varying vec2 vEarInkUV;\n'+m.vertexShader.replace('vPaint = color;', 'vEarInkUV=earInkUV; vPaint = color;');
  m.defaultAttributeValues={...m.defaultAttributeValues,earInkUV:[1.4,1.4]};
  m.fragmentShader='uniform sampler2D uEarInk; varying vec2 vEarInkUV;\n'+m.fragmentShader.replace('if(uBrowProbe>3.5)', 'if(uBrowProbe>4.5){gl_FragColor=vArt.x>200.&&vArt.x<400.?vec4(vEarInkUV/2.8+0.5,1.,1.):vec4(0.,0.,0.,1.);return;}if(uBrowProbe>3.5)').replace('gl_FragColor = vec4(c, 1.0);','c*=texture2D(uEarInk,vEarInkUV/2.8+0.5).rgb;gl_FragColor = vec4(c, 1.0);');
  m.needsUpdate=true;
}
