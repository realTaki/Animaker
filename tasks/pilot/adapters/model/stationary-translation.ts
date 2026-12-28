/** One stationary translation with a compact, differentiable unitless
 * influence. The evaluator can be reused on a control cage and separate
 * accessories; vertices, indices, UVs and bindings are never regenerated.
 * Distances and derivativeStep use the same rest-frame units. */
type V3=[number,number,number];
export function stationaryTranslation(options:{
 axis:0|1|2;distance:number;derivativeStep:number;weight:(x:number,y:number,z:number)=>number;
}){
 const {axis:a,distance:d,derivativeStep:e,weight}=options;
 if(![0,1,2].includes(a)||!Number.isFinite(d)||!(e>0&&Number.isFinite(e)))throw Error('Invalid rest translation or derivative step');
 function at(p:V3){if(!p.every(Number.isFinite))throw Error('Expected a finite rest coordinate');
   const w=weight(...p);if(!Number.isFinite(w)||w<0||w>1)throw Error('Expected influence in [0,1]');return w;}
 function point(x:number,y:number,z:number):V3{const p:V3=[x,y,z];p[a]+=d*at(p);return p;}
 function frame(x:number,y:number,z:number,nx:number,ny:number,nz:number):[V3,V3]{
  const p:V3=[x,y,z],n:V3=[nx,ny,nz];if(!n.every(Number.isFinite))throw Error('Nonfinite normal');
  const w=at(p);if(d===0||w===0)return [p,n];
  const g=n.map((_,j)=>{const u:V3=[...p],v:V3=[...p];u[j]+=e;v[j]-=e;return d*(at(u)-at(v))/(2*e);});
  const determinant=1+g[a];if(!(determinant>1e-5))throw Error('Rest translation reverses or collapses its local frame');
  const t=n[a]/determinant,v=n.map((val,j)=>val-g[j]*t) as V3,L=Math.hypot(...v);
  p[a]+=d*w;return [p,L?v.map(i=>i/L) as V3:v];
 }
 return {point,frame};
}
