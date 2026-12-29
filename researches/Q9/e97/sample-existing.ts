import * as fs from 'node:fs';
import {Vector3} from 'three';
import {createBody} from 'ANIMAKE_LOCAL_PATHS/e97/p003';
import {sampleBodyLeg} from 'ANIMAKE_LOCAL_PATHS/e97/p002';
import {table} from 'ANIMAKE_LOCAL_PATHS/e97/p004';
import {bodyProfile} from 'ANIMAKE_LOCAL_PATHS/e97/p009';
const cfg=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
const bones=new Map<string,any>();
for(const [name,o] of Object.entries(cfg.sourceKnownJoints) as any){const p=new Vector3(...o.xyz);bones.set(name,{getWorldPosition:(v:Vector3)=>v.copy(p)})}
const out:any={inputSHA256:cfg.inputSHA256,arms:{}};
for(const [arm,q]of Object.entries(cfg.arms) as any){
 const fig=createBody({...bodyProfile,leg:q.profile}).figureOf({bones} as any);
 const nu=32,nv=8,lo=cfg.bounds[0],hi=cfg.bounds[1];const grid=sampleBodyLeg(fig,1,lo,hi,0,{radial:nu,longitudinal:nv}).stamp;
 let gerr=0;for(let j=0;j<=nv;j++)for(let i=0;i<=nu;i++){
    const a=(i===nu?0:i/nu)*2*Math.PI,y=lo+(hi-lo)*j/nv,p=fig.leg(1,y,a,0),at=(j*(nu+1)+i)*3;
    gerr=Math.max(gerr,Math.hypot(p.x-grid.position[at],p.y-grid.position[at+1],p.z-grid.position[at+2]))
 }
 const sample=(y:number,a:number)=>{const p=fig.leg(1,y,a,0);if(arm==='B'){
    const bone=fig.bone(1,y),cx=bone.x+table(q.profile,y,4),k=Math.max(-cfg.maxKAbs,Math.min(cfg.maxKAbs,table(q.nonelliptic,y,Math.cos(a)>0?1:2))),g=1+k*Math.sin(2*a)**2;
    p.x=cx+(p.x-cx)*g;p.z=bone.z+(p.z-bone.z)*g;
 }return p.toArray()}
 out.arms[arm]={actualExistingGridSamplerParityMaxM:gerr,actualKnownChartWorldPoints:cfg.samples.map(([y,a]:number[])=>sample(y,a)),actualExistingFigureLegCalledForSamples:cfg.samples.length}
}
fs.writeFileSync(process.argv[3],JSON.stringify(out)+'\n',{flag:'wx'});
