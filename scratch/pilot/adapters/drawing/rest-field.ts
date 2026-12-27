/** Reusable trilinear sampler in character-local coordinates; no camera,
 * mesh name, axis reflection, light, or absolute units are assumed. */
export interface RestField{bounds:number[][];shape:number[];coefficients:number[]}
export function restField(data:RestField){
 const [lo,hi]=data.bounds,S=data.shape;
 if(S.length!==3||lo.length!==3||hi.length!==3||!S.every((n,k)=>Number.isInteger(n)&&n>=2&&hi[k]>lo[k])||S[0]*S[1]*S[2]!==data.coefficients.length)throw Error('Unbound rest-space field');
 return (x:number,y:number,z:number)=>{const p=[x,y,z].map((v,k)=>Math.max(0,Math.min(S[k]-1,(v-lo[k])/(hi[k]-lo[k])*(S[k]-1))));
 const i=p.map((t,k)=>Math.min(S[k]-2,Math.floor(t))),w=p.map((v,k)=>v-i[k]);let s=0;
 for(let a=0;a<2;a++)for(let b=0;b<2;b++)for(let c=0;c<2;c++){const at=((i[0]+a)*S[1]+i[1]+b)*S[2]+i[2]+c;
 s+=data.coefficients[at]*(a?w[0]:1-w[0])*(b?w[1]:1-w[1])*(c?w[2]:1-w[2]);}return s;};
}

/** 2D atlas for trilinear fragment sampling on WebGL2 and ordinary 8-bit
 * texture formats. The last two lattice axes are hardware-interpolated;
 * explicitly interpolate the first axis so neighbouring slices never bleed. */
export function atlasField(data:RestField){
 restField(data);const [sx,sy,sz]=data.shape,m=Math.min(...data.coefficients),M=Math.max(...data.coefficients),r=M-m||1;
 return {width:sz,height:sx*sy,value:Uint8Array.from(data.coefficients,v=>Math.round(255*(v-m)/r)),range:[m,r]};
}
