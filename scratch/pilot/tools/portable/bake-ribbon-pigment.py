"""Offline only: bake rest-space GLSL pigment onto intrinsic ribbon charts.
Input is trusted local project-generated shader + arrays. No scene, lighting,
camera pose, source images or screenshots enter the texture. Uses Chromium
WebGL 2 with SwiftShader; viewing/exporting the finished GLB does not.
"""
import argparse,base64,hashlib,io,json,os
from pathlib import Path
import numpy as np
from scipy import ndimage
from PIL import Image
from playwright.sync_api import sync_playwright

BAKE="""(s)=>{
const cn=document.createElement('canvas');cn.width=cn.height=s.size;
const gl=cn.getContext('webgl2',{antialias:false,alpha:true,premultipliedAlpha:false,preserveDrawingBuffer:true});
if(!gl)throw Error('WebGL2 required for offline pigment evaluation');
const vs=`#version 300 es
precision highp float;in vec2 atlas;in vec2 art;in vec4 paint;
out vec2 vArt;out vec3 vDraw;
void main(){vArt=art;vDraw=paint.rgb;gl_Position=vec4(2.0*atlas.x-1.0,1.0-2.0*atlas.y,0.,1.);}`;
const fs=`#version 300 es
precision highp float;in vec2 vArt;in vec3 vDraw;out vec4 frag;
`+s.shader+`
vec3 encoded(vec3 v){vec3 a=12.92*v;vec3 b=1.055*pow(max(v,vec3(0)),vec3(1./2.4))-.055;return mix(b,a,lessThanEqual(v,vec3(.0031308)));}
void main(){float ign;frag=vec4(encoded(decorate(vDraw,0.,ign)),1.);}`;
const program=gl.createProgram();
for(const [key,code] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){const sh=gl.createShader(key);gl.shaderSource(sh,code);gl.compileShader(sh);if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));gl.attachShader(program,sh);}
gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));gl.useProgram(program);
const dec=(b64,ctor)=>new ctor(Uint8Array.from(atob(b64),i=>i.charCodeAt(0)).buffer);
const attr=(name,a,n)=>{const idx=gl.getAttribLocation(program,name),b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,a,gl.STATIC_DRAW);gl.enableVertexAttribArray(idx);gl.vertexAttribPointer(idx,n,gl.FLOAT,false,0,0);};
attr('atlas',dec(s.uv,Float32Array),2);attr('art',dec(s.art,Float32Array),2);attr('paint',dec(s.drawing,Float32Array),4);
const ib=gl.createBuffer(),id=dec(s.indices,Uint32Array);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,id,gl.STATIC_DRAW);
gl.disable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);gl.disable(gl.BLEND);gl.disable(gl.DITHER);gl.viewport(0,0,s.size,s.size);
gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);gl.drawElements(gl.TRIANGLES,id.length,gl.UNSIGNED_INT,0);
for(const t of s.rects.filter(t=>t.flat)){
const x=t.origin[0]/s.size,y=t.origin[1]/s.size,r=x+t.width/s.size,b=y+t.height/s.size;
attr('atlas',new Float32Array([x,y,r,y,x,b,x,b,r,y,r,b]),2);
attr('art',new Float32Array(Array.from({length:6},()=>t.art).flat()),2);
attr('paint',new Float32Array(Array.from({length:6},()=>[...t.drawing,0]).flat()),4);gl.drawArrays(gl.TRIANGLES,0,6);}
const err=gl.getError();if(err)throw Error('GPU pigment bake failed: '+err);return cn.toDataURL('image/png');}"""

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix",type=Path)
    args=parser.parse_args();p=args.prefix
    s=json.loads(Path(str(p)+'.json').read_text())
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'),args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage','--single-process'])
        page=b.new_page();raw=page.evaluate(BAKE,s);b.close()
    im=np.asarray(Image.open(io.BytesIO(base64.b64decode(raw.split(',')[1]))).convert('RGBA')).copy()
    rgb=im[:,:,:3].copy();g=s['padding']
    for t in s['rects']:
        x,y=t['origin'];w,h=t['width'],t['height']
        y0=y-g;y1=y+h+g;x0=x-g;x1=x+w+g
        alpha=im[y0:y1,x0:x1,3]>127
        if alpha.sum()<max(1,(w-2)*(h-2)*.997):
            raise ValueError(f"Unexpected uncovered ribbon area at {x},{y}: {alpha.sum()}/{w*h}")
        yi,xi=ndimage.distance_transform_edt(~alpha,return_distances=False,return_indices=True)
        rgb[y0:y1,x0:x1]=im[y0:y1,x0:x1,:3][yi,xi]
    # Mip levels should not mix black unused space into a distant character.
    occupied=np.zeros(rgb.shape[:2],bool)
    for t in s['rects']:
        x,y=t['origin'];occupied[y-g:y+t['height']+g,x-g:x+t['width']+g]=True
    rgb[~occupied]=np.median(rgb[occupied],axis=0).astype(np.uint8)
    png=Path(str(p)+'.png');Image.fromarray(rgb).save(png,compress_level=9)
    meta={'source':s['hash'],'png':hashlib.sha256(png.read_bytes()).hexdigest(),'size':s['size'],'islands':len(s['rects'])}
    Path(str(p)+'.manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,png.stat().st_size)
if __name__=='__main__':main()
