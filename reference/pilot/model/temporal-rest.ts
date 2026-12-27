import form from '../profile/pilot-form.json';
import {stationaryTranslation} from '../../../base/model/stationary-translation';
const t=form.temporalRest,s=(a:number,b:number,x:number)=>{let u=Math.max(0,Math.min(1,(x-a)/(b-a)));return u*u*(3-2*u);};
const band=(v:number[],x:number)=>s(v[0],v[1],x)*(1-s(v[2],v[3],x));
// This layer is in the shared bind frame, in metres, with +Z anterior.
// The posterior attachment below the lobule stays on its original collar.
export const authoredTemple=stationaryTranslation({axis:2,distance:-t.backMm*.001,derivativeStep:.00001,
 weight:(x,y,z)=>s(t.side[0],t.side[1],Math.abs(x))*band(t.vertical,y)*band(t.depth,z)*
 (1-(1-s(t.collarDepth[0],t.collarDepth[1],z))*(1-s(t.collarHeight[0],t.collarHeight[1],y)))});
