import * as T from 'three';
import {clippedContinuousPigment} from '../../base/neutral-study/continuous-pigment.mjs';
/** Role-specific alpha-free, gently irregular crown shine. The lower
 * frequency band and continuous fixed weighted color remove harsh separate
 * triangular fragments. Keep the actual parent material and geometry. */
export function makeContinuousCrownGlint(q,parent,ordinal,style='smooth'){
 if(!['smooth','satin'].includes(style))throw Error('Unknown continuous pigment style');
 if(q.layer==='lining'||q.layer==='scalp'||(!q.accent&&q.layer!=='inner'))return null;
 const shade=new T.Color(q.layer==='inner'?0x746578:ordinal%3===0?0x7b6c7e:0x736579);
 const fields=(x,y,z,u)=>{
  const center=.785+.022*Math.sin(2*Math.PI*u*3+ordinal)+.007*Math.sin(u*37+ordinal*.57),w=.016+.006*Math.sin(u*23+ordinal*1.6),a=y-center,m=Math.sin(u*19+ordinal*1.7)-(-.08+.22*Math.sin(ordinal*.73));
  return[a+w,w-a,m];
 };
 const g=clippedContinuousPigment(parent.geometry,{fields,faceFilter:u=>!u.some(x=>x<.025||x>.475),paint:shade.toArray(),...(style==='satin'?{taper:[.0045,.0045,.16],strength:1}:{})});if(!g)return null;
 const m=new T.Mesh(g,new T.MeshBasicMaterial({vertexColors:true,side:T.FrontSide}));m.name=q.name+' / surface pigment glint';m.userData={region:'hair',layer:q.layer,decoration:true};return m;
}
