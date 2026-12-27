import {BufferGeometry,Color,DoubleSide,Float32BufferAttribute,Mesh,MeshBasicMaterial} from 'three';
/** Cubic ink strip on a stationary 3D surface. Controls are [x,y,halfWidth]
 * in rest units and work with either side of a bilateral head. */
export function surfaceStroke(name:string,c:number[][],surface:(x:number,y:number)=>number,tint:number,lift:number,steps=44){
 if(c.length!==4||c.some(v=>v.length!==3||v.some(k=>!Number.isFinite(k)))||steps<2)throw Error('Invalid solid stroke');
 const pos:number[]=[],idx:number[]=[];for(let i=0;i<=steps;i++){const t=i/steps,s=1-t,w=[s*s*s,3*s*s*t,3*s*t*t,t*t*t],dw=[-3*s*s,3*s*s-6*s*t,6*s*t-3*t*t,3*t*t],val=(col:number,v:number[])=>c.reduce((a,b,j)=>a+b[col]*v[j],0),x=val(0,w),y=val(1,w),r=val(2,w),dx=val(0,dw),dy=val(1,dw),len=Math.max(1e-8,Math.hypot(dx,dy));
  for(const k of [-1,0,1]){const px=x-dy*r*k/len,py=y+dx*r*k/len;pos.push(px,py,surface(px,py)+lift*(1.0+.15*(1-k*k)));}
  if(i)for(let j=0;j<2;j++){const a=(i-1)*3+j,b=a+3;idx.push(a,a+1,b+1,a,b+1,b);}}
 const g=new BufferGeometry();g.setAttribute('position',new Float32BufferAttribute(pos,3));g.setIndex(idx);g.computeVertexNormals();
 const m=new Mesh(g,new MeshBasicMaterial({color:new Color(tint),side:DoubleSide}));m.name=name;return m;
}
