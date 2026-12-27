// Role-specific fixed anatomical eye-mark sculpt. The actual connected
// eyelid aperture, closed sclera, iris, pupil and skin topology are NOT
// replaced. These are the existing surface ink meshes, not camera-facing
// strokes. Every expression applies the same neutral geometric treatment
// before its existing actual morph pose is generated.
const sq=x=>x*x;
function rewriteStrip(mesh,nx,ny,skin,factor,center=false){
 const p=mesh.geometry.attributes.position;
 if(p.count!==(nx+1)*(ny+1))throw Error('Unexpected authored eye strip topology '+mesh.name);
 const old=Array.from({length:p.count},(_,i)=>[p.getX(i),p.getY(i),p.getZ(i)]);
 for(let j=0;j<=ny;j++)for(let i=0;i<=nx;i++){
  const k=j*(nx+1)+i,q=old[k],A=old[i],B=old[ny*(nx+1)+i],base=center?A.map((v,k)=>(v+B[k])*.5):A,u=i/nx;
  // Preserve the precise lower/inner eyelid edge for the main upper ink
  // strip, while reducing its overlarge black silhouette above the edge.
  const v=factor(u),x=base[0]+(q[0]-base[0])*v,y=base[1]+(q[1]-base[1])*v;
  const before=skin(q[0],q[1]),after=skin(x,y);let z=base[2]+(q[2]-base[2])*v;
  if(before!==null&&after!==null)z=q[2]+after-before;
  p.setXYZ(k,x,y,z);
 }
 p.needsUpdate=true;mesh.geometry.computeVertexNormals();mesh.geometry.computeBoundingSphere();
}
export function refineEyeInk(root,skin,mode=true){
 for(const part of root.children){
  if(!part.isMesh)continue;
  if(/^(left|right) upper eyeliner$/.test(part.name))rewriteStrip(part,44,3,skin,u=>(mode==='faceted'?1.00:.86)+.10*sq(u));
  else if(/^(left|right) tapered outer wing$/.test(part.name))rewriteStrip(part,42,5,skin,u=>(mode==='faceted'?.99:.84)+.06*u);
  else if(/^(left|right) shorter lash spike$/.test(part.name))rewriteStrip(part,25,3,skin,()=>mode==='faceted'?.90:.80,true);
  else if(/^(left|right) brow$/.test(part.name)){
   // The bare source reliably places the brow higher in front and
   // oblique views. Lift its original narrow true 3D surface along the
   // actual skin, without enlarging the brow-bone or changing the orbit.
   const p=part.geometry.attributes.position;
   for(let i=0;i<p.count;i++){
    const x=p.getX(i),y=p.getY(i),z=p.getZ(i),v=y+.042,b=skin(x,y),a=skin(x,v);
    p.setXYZ(i,x,v,z+(a!==null&&b!==null?a-b:0));
   }
   p.needsUpdate=true;part.geometry.computeVertexNormals();part.geometry.computeBoundingSphere();
  }
 }
}
