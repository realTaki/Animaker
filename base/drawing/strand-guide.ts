import {Vector2,Vector4} from "three";
export type StrandStation={yaw:number;tips:number[][];side:number[];edges?:number[][];roots?:number[][]};
/** A combed tuft stays the same connected skinned surface. Move an
 * indexed tuft about its planted roots with smoothly interpolated artist
 * corrections in the signed, head-local camera plane. There is no atlas. */
export function makeStrandGuide(stations:StrandStation[]){
 if(stations.length<2)throw Error("Need two or more strand poses");
 const n=stations[0].tips.length;
 if(stations[0].yaw!==0||[...stations[0].tips,stations[0].side,...(stations[0].edges||[]),...(stations[0].roots||[])].some(v=>v.some(x=>Math.abs(x)>1e-7)))throw Error("Place asymmetric neutral locks on the real rest mesh, not yaw zero.");
 if(!n||stations.some((st,i)=>!Number.isFinite(st.yaw)||(i>0&&st.yaw<=stations[i-1].yaw)||st.tips.length!==n||(st.roots&&(st.roots.length!==n||st.roots.some(p=>p.length!==2||p.some(x=>!Number.isFinite(x)))))||(st.edges&&st.edges.length!==n)||st.side.length!==4||[...st.tips,st.side,...(st.edges||[])].some(v=>v.length!==4||v.some(x=>!Number.isFinite(x)))))throw Error("Invalid strand pose");
 const values=Array.from({length:n},()=>new Vector4()),uTuftRoots={value:Array.from({length:n},()=>new Vector2())},uTuftEdges={value:Array.from({length:n},()=>new Vector4())},uTuftTips={value:values},uSideLocks={value:new Vector4()};
 function update(deg:number){const a=Math.abs(deg);let k=0;while(k<stations.length-2&&a>stations[k+1].yaw)k++;const l=stations[k],r=stations[k+1],q=Math.max(0,Math.min(1,(a-l.yaw)/(r.yaw-l.yaw))),t=q*q*(3-2*q);
  for(let j=0;j<n;j++){const s=deg<0?n-1-j:j;values[j].fromArray(l.tips[s].map((v,h)=>v+(r.tips[s][h]-v)*t));const ls=l.edges?.[s]||[0,0,0,0],rs=r.edges?.[s]||[0,0,0,0];const rs0=l.roots?.[s]||[0,0],rs1=r.roots?.[s]||[0,0];uTuftRoots.value[j].fromArray(rs0.map((v,h)=>v+(rs1[h]-v)*t));uTuftEdges.value[j].fromArray(ls.map((v,h)=>v+(rs[h]-v)*t));}uSideLocks.value.fromArray(l.side.map((v,h)=>v+(r.side[h]-v)*t));}
 update(0);return{uniforms:{uTuftTips,uTuftEdges,uTuftRoots,uSideLocks},update,n};
}
