import type {BufferGeometry} from "three";
/** Highest real triangle of the *finished* mesh along its local +Z drawing
 * axis. A spatial grid supports thousands of ink samples cheaply. Unlike an
 * analytic SDF, it incorporates remeshing, edits and the actual eyelid socket.
 * Optional axes reorder the two projection coordinates and signed depth (e.g.
 * [2,1,0],-1 returns the farthest outward −X depth at local Z,Y).
 * Return null rather than silently extrapolating outside the surface. */
export function triangleAnchor(g:BufferGeometry,accept:(i:number,g:BufferGeometry)=>boolean=()=>true,step=.005,axes:readonly [number,number,number]=[0,1,2],direction:1|-1=1){
 if(!(step>0)||new Set(axes).size!==3||axes.some(k=>k<0||k>2))throw Error("Invalid surface sampling step");const p=g.getAttribute("position"),ind=g.getIndex(),n=ind?ind.count:p.count;
 const ax0=(i:number)=>p.getComponent(i,axes[0]),ax1=(i:number)=>p.getComponent(i,axes[1]),ayZ=(i:number)=>direction*p.getComponent(i,axes[2]);
 const cells=new Map<string,number[]>(),tris:number[][]=[];
 for(let i=0;i<n;i+=3){const ids=[0,1,2].map(k=>ind?ind.getX(i+k):i+k);if(!ids.every(j=>accept(j,g)))continue;
 const [a,b,c]=ids,ax=ax0(a),ay=ax1(a),az=ayZ(a),bx=ax0(b)-ax,by=ax1(b)-ay,bz=ayZ(b)-az,cx=ax0(c)-ax,cy=ax1(c)-ay,cz=ayZ(c)-az,det=bx*cy-by*cx;if(Math.abs(det)<1.e-13)continue;
 const id=tris.length;tris.push([ax,ay,az,bx,by,bz,cx,cy,cz,1/det,a,b,c]);
 for(let x=Math.floor((ax+Math.min(0,bx,cx))/step);x<=Math.floor((ax+Math.max(0,bx,cx))/step);x++)
 for(let y=Math.floor((ay+Math.min(0,by,cy))/step);y<=Math.floor((ay+Math.max(0,by,cy))/step);y++){const key=x+":"+y;const bucket=cells.get(key);if(bucket)bucket.push(id);else cells.set(key,[id]);}}
 return (x:number,y:number):{depth:number;ids:number[];weights:number[]}|null=>{let top=-Infinity,hit:{depth:number;ids:number[];weights:number[]}|null=null;
 for(const i of cells.get(Math.floor(x/step)+":"+Math.floor(y/step))??[]){const [ax,ay,az,bx,by,bz,cx,cy,cz,s,a,b,c]=tris[i],dx=x-ax,dy=y-ay,u=(dx*cy-dy*cx)*s,v=(bx*dy-by*dx)*s;
 if(u>=-1.e-6&&v>=-1.e-6&&u+v<=1.000001){const depth=az+u*bz+v*cz;if(depth>top){top=depth;hit={depth,ids:[a,b,c],weights:[1-u-v,u,v]};}}}return hit;};
}

export function triangleFront(g:BufferGeometry,accept:(i:number,g:BufferGeometry)=>boolean=()=>true,step=.005,axes:readonly [number,number,number]=[0,1,2],direction:1|-1=1){
 const locate=triangleAnchor(g,accept,step,axes,direction);return (x:number,y:number)=>locate(x,y)?.depth??null;
}
