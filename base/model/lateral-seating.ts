import type {BufferGeometry} from 'three';
/** Bake the neutral optical shell into a continuous side opening. At a fixed
 * (y,z) the profile projection cannot move. A real triangle behind that row
 * provides a fixed rear support plane; the frontal surface is a strict lower
 * bound so seating the globe cannot force it through the visible skin.
 * y up, z forward, x lateral, metres. No camera enters the runtime scene. */
export function seatLateralOptic(surface:(z:number,y:number)=>number|null,opt:{run:number;rise:number;clearance:number;profileClearance:number},sign:number){
 if(!(opt.run>0&&opt.rise>0&&opt.clearance>=0&&opt.profileClearance>=0&&(sign===1||sign===-1)))throw Error('Invalid stationary lateral support');
 const soft=.00015,k=opt.rise;
 return (g:BufferGeometry)=>{const p=g.getAttribute('position');for(let i=0;i<p.count;i++){
  const x=sign*p.getX(i),y=p.getY(i),z=p.getZ(i),h=surface(z,y);if(h===null)continue;
  let roof=-Infinity;for(let j=1;j<=100;j++){const d=opt.run*j/100,q=surface(z-d,y);if(q!==null)roof=Math.max(roof,q-k*d);}
  const high=roof-opt.clearance,low=h+opt.profileClearance;if(high<low||x<=low||x<=high-.0006)continue;
  const d=(high-x)/soft,v=high-soft*Math.log1p(Math.exp(d));p.setX(i,sign*Math.max(low,v));}
  p.needsUpdate=true;g.computeVertexNormals();g.computeBoundingSphere();};
}
