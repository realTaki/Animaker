/** A sparse, tapered brush mark in coordinates attached to a real hair leaf.
 * c ranges across the strip; h is its authored longitudinal rest height.
 * Handles belong to the character, not to the screen or a yaw station. */
export type StrandBrush = {leaf:number; h:[number,number]; c:[number,number,number]; radius:number; strength:number};
export function strandBrushGLSL(rows:readonly StrandBrush[]):string {
 const fmt=(v:number)=>{if(!Number.isFinite(v))throw Error("Non-finite strand stroke");return v.toFixed(6)};
 return rows.map(p=>{if(!Number.isInteger(p.leaf)||p.leaf<1||p.h[1]<=p.h[0]||p.radius<=0||p.strength<0||p.strength>1)throw Error("Invalid strand stroke");
 return `if(abs(leaf-${fmt(p.leaf)})<.25){float t=clamp((y-${fmt(p.h[0])})/${fmt(p.h[1]-p.h[0])},0.,1.);float mid=mix(mix(${fmt(p.c[0])},${fmt(p.c[1])},t),mix(${fmt(p.c[1])},${fmt(p.c[2])},t),t);float d=abs(c-mid)*wide;float r=${fmt(p.radius)}*sin(3.141593*t);streak=max(streak,${fmt(p.strength)}*smoothstep(0.,.14,t)*(1.-smoothstep(.78,1.,t))*(1.-smoothstep(max(0.,r-.25),r+.45,d)));}`;}).join("\n");
}
