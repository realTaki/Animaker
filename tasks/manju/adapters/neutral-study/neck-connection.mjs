// Versioned connected head/neck surface. Each loop contains corresponding
// ordered vertices in world space and shares the same seam and angular slots.
// Non-monotone vertical stations under the chin are intentional: the actual
// underside turns back above the chin before descending as the neck.
import {cardinalWeights} from './quad-cage.mjs';
const TAU=Math.PI*2;
function interp(rows,t){const b=cardinalWeights(t,rows.length),p=[0,0,0];for(const [i,w] of b)for(let k=0;k<3;k++)p[k]+=w*rows[i][k];return p}
export function connectedHeadPoint(u,v,head,loops,{junction=.22,lowerFraction=40/140}={}){
 if(v>=lowerFraction){return head(u,junction+(1-junction)*(v-lowerFraction)/(1-lowerFraction))}
 const a=TAU*u,d=Math.acos(Math.cos(a))/Math.PI,s=Math.sin(a)<0?-1:1;
 const list=loops.map(row=>typeof row==='function'?row(u):interp(row,d).map((x,i)=>i===0?s*x:x));
 list.push(head(u,junction));return interp(list,v/lowerFraction);
}
