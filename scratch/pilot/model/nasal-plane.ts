import form from '../profile/pilot-form.json';
const spec=form.nasalPlane,white:[number,number,number]=[1,1,1];
const tint=spec.tintSRGB.map(c=>c<=.04045?c/12.92:((c+.055)/1.055)**2.4);
/** A small authored alar plane on the subdivided nose, multiplied in linear
 * light so the same mark survives both web and ordinary glTF illumination. */
export function nosePlane(x:number,y:number,z:number):[number,number,number] {
 x*=1000;y*=1000;if(z*1000<spec.minDepthMm||Math.abs(x)>6||Math.abs(y-1500)>7)return white;
 const v=spec.insideMm;let inside=false,d=Infinity;
 for(let i=0,j=v.length-1;i<v.length;j=i++){
  const [xa,ya]=v[j],[xb,yb]=v[i],dx=xb-xa,dy=yb-ya;
  if((ya>y)!==(yb>y)&&x<(xb-xa)*(y-ya)/(yb-ya)+xa)inside=!inside;
  const t=Math.min(1,Math.max(0,((x-xa)*dx+(y-ya)*dy)/(dx*dx+dy*dy)));
  d=Math.min(d,Math.hypot(x-xa-t*dx,y-ya-t*dy));
 }
 const t=Math.min(1,Math.max(0,.5+(inside?d:-d)/(2*spec.edgeMm))),w=t*t*(3-2*t);
 return [1+(tint[0]-1)*w,1+(tint[1]-1)*w,1+(tint[2]-1)*w];
}
