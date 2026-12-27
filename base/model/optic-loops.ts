import {BufferGeometry,Float32BufferAttribute} from 'three';
/** Explicit, editable optical disk. The stable IDs are centre=0, followed
 * by concentric rings (j,sector). The outer edge is the authored lid contour,
 * not an oval stamp. Entire surface is a height graph over frontal XY: depth
 * control edits cannot make a front triangle turn inside out. */
export type OpticLoops={depthMm:number[][];rings:number;sectors:number;irisAnchorX:number;rimBlend:number;profileClearanceMm:number};
export function depthBrush(keys:number[][]){
 const ny=keys.length,nx=keys[0]?.length??0;if(ny<4||nx<4||keys.some(r=>r.length!==nx||r.some(v=>!Number.isFinite(v))))throw Error('Invalid optic controls');
 const bases=(t:number,N:number)=>{t=Math.max(0,Math.min(1,t))*(N-1);const i=Math.floor(t),a=t-i,b=1-a;return {i:[i-1,i,i+1,i+2].map(k=>Math.max(0,Math.min(N-1,k))),w:[b*b*b/6,(3*a*a*a-6*a*a+4)/6,(-3*a*a*a+3*a*a+3*a+1)/6,a*a*a/6]};};
 return (t:number,v:number)=>{const x=bases(t,nx),y=bases(v,ny);let a=0;for(let j=0;j<4;j++)for(let i=0;i<4;i++)a+=keys[y.i[j]][x.i[i]]*y.w[j]*x.w[i];return a*.001;};
}
type XY=[number,number];
export function opticDisk(side:number,nr:number,ns:number,center:XY,boundary:(s:number)=>XY,depth:(x:number,y:number)=>number,uv:(x:number,y:number)=>XY,back=false){
 if(!Number.isInteger(nr)||!Number.isInteger(ns)||nr<3||ns<16||(side!==-1&&side!==1))throw Error('Invalid closed optical layout');
 const pos:number[]=[],tex:number[]=[],idx:number[]=[],g=new BufferGeometry();
 function push(x:number,y:number){pos.push(side*x,y,depth(x,y));tex.push(...uv(x,y));}
 push(...center);const ix=(r:number,j:number)=>r===0?0:1+(r-1)*ns+(j+ns)%ns;
 for(let i=1;i<=nr;i++)for(let j=0;j<ns;j++){const b=boundary(j/ns),q=i/nr,x=center[0]+q*(b[0]-center[0]),y=center[1]+q*(b[1]-center[1]);push(x,y);
 const a=ix(i-1,j),c=ix(i,j),d=ix(i,j+1);if(i===1)idx.push(a,c,d);else idx.push(a,c,d,a,d,ix(i-1,j+1));}
 // Boundary starts at nasal corner and follows the upper lid to temporal.
 // That traversal is clockwise in undistorted +X,+Y projection.
 if((side===1)!==back)for(let j=0;j<idx.length;j+=3)[idx[j+1],idx[j+2]]=[idx[j+2],idx[j+1]];
 g.setAttribute('position',new Float32BufferAttribute(pos,3));g.setAttribute('uv',new Float32BufferAttribute(tex,2));g.setIndex(idx);g.computeVertexNormals();return g;
}

/** A fixed, orientation-preserving lateral sculpt on an optical assembly.
 * The control lattice is author-space, not an angle lookup; glTF contains
 * only resulting vertices. One continuous field controls all blink states. */
export function opticSideSeat(s:{xRangeMm:number[];yRangeMm:number[];insetMm:number[][]}){
 const dx=s.xRangeMm[1]-s.xRangeMm[0],dy=s.yRangeMm[1]-s.yRangeMm[0],read=depthBrush(s.insetMm);
 if(dx<=0||dy<=0)throw Error('Invalid optical control footprint');
 const move=(ax:number,y:number)=>read((ax*1000-s.xRangeMm[0])/dx,(y*1000-s.yRangeMm[0])/dy);
 for(let iy=0;iy<=12;iy++)for(let ix=0;ix<=40;ix++){const x=(s.xRangeMm[0]+dx*ix/40)*.001,y=(s.yRangeMm[0]+dy*iy/12)*.001;if(1+(move(x+.00001,y)-move(x-.00001,y))/.00002<.24)throw Error('An optic control edit folds the frontal chart');}
 return (x:number,y:number)=>x+Math.sign(x)*move(Math.abs(x),y);
}

/** Reduce the sagittal (front/back) span of a stationary corneal pigment
 * region without moving its frontal chart, outer ring or changing a single
 * UV. Meridional heights come from this particular manufactured eye; no
 * camera, joint rotation or per-view material data enter the calculation. */
export function cornealChord(g:BufferGeometry,rings:number,sectors:number,p:{strength:number;slopeMmPerU:number;limitMm:number;outerBand:number[]}){
 const a=g.getAttribute('position'),uv=g.getAttribute('uv');if(a.count!==1+rings*sectors)throw Error('Unexpected semantic optic disk');
 const q=(x:number)=>Math.max(0,Math.min(1,x)),s=(a:number,b:number,x:number)=>{const t=q((x-a)/(b-a));return t*t*(3-2*t);};
 if(p.strength<0||p.strength>1||p.limitMm<=0||p.outerBand[1]<=p.outerBand[0])throw Error('Invalid optical chord profile');
 const station:number[]=[],scale=.001*p.slopeMmPerU;
 for(let j=0;j<41;j++){const v=-1+j/20;let z=0,w=0;for(let k=0;k<a.count;k++){const u=uv.getX(k),d=uv.getY(k)-v;
    const weight=Math.exp(-.5*((u/.11)**2+(d/.08)**2));if(weight<1e-6)continue;w+=weight;z+=weight*(a.getZ(k)-scale*u);}
    station.push(w>1e-9?z/w:a.getZ(0));}
 for(let i=0;i<a.count;i++){const u=uv.getX(i),v=uv.getY(i),t=q((v+1)/2)*40,j=Math.min(39,Math.floor(t)),z0=station[j]*(1-(t-j))+station[j+1]*(t-j);
    const ring=i===0?0:1+Math.floor((i-1)/sectors),rw=1-s(.79,.99,ring/rings),w=rw*(1-s(p.outerBand[0],p.outerBand[1],Math.abs(u)));
    const dz=Math.max(-p.limitMm*.001,Math.min(p.limitMm*.001,z0+scale*u-a.getZ(i)));a.setZ(i,a.getZ(i)+p.strength*w*dz);}
 a.needsUpdate=true;g.computeVertexNormals();g.computeBoundingSphere();
}

/** Bevel the outside of an indexed pair of pupil-centred ocular disks in
 * rest space. Each posterior point moves along its own posterior→anterior
 * chord, never past the anterior point; the eye's visible optical surface
 * and iris stay fixed. The cap rim is bridged only after this operation. */
export function bevelPosteriorAnnulus(front:BufferGeometry,back:BufferGeometry,rings:number,sectors:number,
    profile:{fraction:number;radialRange:readonly number[];temporalRange:readonly number[]}){
    const f=front.getAttribute('position'),b=back.getAttribute('position');
    const span=(p:readonly number[])=>p.length===2&&p.every(Number.isFinite)&&p[0]>=0&&p[0]<p[1]&&p[1]<=1;
    if(!Number.isInteger(rings)||!Number.isInteger(sectors)||rings<2||sectors<4||f.count!==1+rings*sectors||
       b.count!==f.count||!(profile.fraction>0&&profile.fraction<=1)||!span(profile.radialRange)||!span(profile.temporalRange))throw Error('Invalid paired annulus or posterior bevel');
    const smooth=(t:number,s:readonly number[])=>{const x=Math.max(0,Math.min(1,(t-s[0])/(s[1]-s[0])));return x*x*(3-2*x);};
    for(let i=1;i<=rings;i++)for(let j=0;j<sectors;j++){
        // Sectors start at the nose, traverse upper margin, then come back on the lower lid.
        const t=.5-.5*Math.cos(2*Math.PI*j/sectors),w=(1-profile.fraction)*smooth(i/rings,profile.radialRange)*smooth(t,profile.temporalRange);
        if(!w)continue;
        const k=1+(i-1)*sectors+j;for(let h=0;h<3;h++){const base=b.getComponent(k,h);b.setComponent(k,h,base+w*(f.getComponent(k,h)-base));}
    }
    b.needsUpdate=true;back.computeVertexNormals();back.computeBoundingBox();back.computeBoundingSphere();
}
