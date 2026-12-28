// Independent character-specific lower surface stations. Each ray from 0°
// front to 180° rear has explicit editable x/y/z at the connection loops.
// These are small authored mesh controls, not camera-derived billboards.
function ellipse(y,rx,rz,zc=-.025,raise=0){
 return Array.from({length:7},(_,j)=>{const t=j*Math.PI/6;return [rx*Math.sin(t),y+raise*(1-Math.cos(t))/2,zc+rz*Math.cos(t)]});
}
export function neckLoops(head){
 return [
  ellipse(-.465,.242,.170,.014),
  ellipse(-.315,.225,.159,-.010),
  ellipse(-.178,.149,.135,-.025),
  ellipse(-.075,.114,.127,-.024),
  // Inner neck joins behind the chin, with actual rear neck curvature.
  [[0,.034,.129],[.061,.042,.110],[.105,.050,.054],[.118,.064,-.020],[.110,.074,-.100],[.060,.083,-.155],[0,.093,-.173]],
  // Under-chin turn may be higher than the front chin in Y.
  [[0,.014,.204],[.075,.026,.180],[.119,.051,.111],[.145,.084,-.012],[.133,.104,-.120],[.075,.115,-.171],[0,.116,-.188]],
  // A distinct mandible-to-occiput boundary, not a closed head pole.
  [[0,.003,.304],[.076,.017,.292],[.153,.068,.190],[.206,.104,.035],[.178,.132,-.115],[.104,.146,-.177],[0,.155,-.196]],
  (u)=>{const a=u*Math.PI*2,y=.085+.108*(1-Math.cos(a))/2;return head(u,y)}
 ];
}
