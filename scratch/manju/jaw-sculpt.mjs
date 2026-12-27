// Character-specific fixed anterior mandible refinement. The two physical
// amplitudes were selected by fitting the true descendant ring projection
// to source lower skin/ink termination on fit views only; no camera is
// used at runtime. This raises the lateral jaw arc more than the central
// point, keeping a sharper anime chin without moving the mouth or ears.
export const JAW_AMPLITUDES_H=Object.freeze([.00446402727735729,.01983743355996749]);
const sat=x=>Math.max(0,Math.min(1,x)),s=x=>{x=sat(x);return x*x*(3-2*x)};
export function mandiblePoint(p){
 const [x,y,z]=p,w=s((y+.06)/.07)*s((.095-y)/.045)*s((z-.12)/.10);
 const [a,b]=JAW_AMPLITUDES_H,d=w*(a*Math.exp(-.5*(x/.06)**2)+b*Math.exp(-.5*((Math.abs(x)-.12)/.06)**2));
 return d===0?p.slice():[x,y+d,z]
}
