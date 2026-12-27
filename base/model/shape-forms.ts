/** Neutral (exportable) geometry corrections, in drawing metres. No view or texture lookup. */
import {table} from "./form";
const ramp=(a:number,b:number,x:number)=>{const t=Math.min(1,Math.max(0,(x-a)/(b-a)));return t*t*(3-2*t);};
export function roundChin(x:number,y:number,z:number,bottom:number,cfg:{liftAtRamusMm:number,chinRadiusGain:number,chinBandMm:number}):[number,number] {
    const front=ramp(.01,.06,z),h=(y-bottom)*1000;
    const lift=cfg.liftAtRamusMm*.001*ramp(0,.055,Math.abs(x))*(1-ramp(32,68,h))*front;
    return [x*(1+cfg.chinRadiusGain*Math.exp(-Math.max(0,h)/cfg.chinBandMm)*front),y+lift];
}
export function taperLock(c:number,t:number,width:number){return c*(1-(1-width)*ramp(.32,.51,t)*(1-ramp(.78,1,t)));}
/** Signed neutral displacement in metres along any author-chosen rest axis.
 * Each station stores [distance along strand in mm, edge -1 mm, edge +1 mm].
 * Adjacent hair, clothing and other ribbons can pin either edge independently.
 * Quarter-turn silhouettes constrain depth; there is no camera at runtime. */
export function ribbonDepthOffset(rows:number[][],stationMm:number,across:number):number{
 const left=table(rows,stationMm,1),right=table(rows,stationMm,2);
 return .001*(left+(right-left)*Math.max(0,Math.min(1,(across+1)*.5)));
}
export function fringeLift(t:number,liftMm:number){return liftMm*.001*ramp(.50,.97,t);}

/** A connected, combed hair leaf. End sections tighten, the ridge is biased to
 * either edge, and recedes at both the root and the free end. Parameters are
 * physical millimetres and longitudinal fractions, independent of a face. */
export type LeafSection = {ridgeMm:number,ridgeBias:number,thin:number,tipSweepMm:number,tipDropMm:number,rootSweepMm:number,restTipOffsetMm?:readonly number[]};
export function combLeaf(c:number,t:number,split:number,p:LeafSection){
 const offset=p.restTipOffsetMm??[0,0,0];
 const free=ramp(split,1,t),b=Math.max(0,c<p.ridgeBias?(c+1)/(p.ridgeBias+1):(1-c)/(1-p.ridgeBias));
 return {across:c*(1-p.thin*free),ridge:p.ridgeMm*.001*Math.pow(b,1.65)*Math.sin(Math.PI*t)**1.3,
  advance:.001*offset[2]*free,sweep:.001*((p.tipSweepMm+offset[0])*free+p.rootSweepMm*Math.sin(Math.PI*t)**2*Math.max(1-Math.abs(c),free)),drop:.001*(p.tipDropMm-offset[1])*free};
}

/** Inverse sample coordinates for a neutral cranial volume. Shape the vault
 * independently from the lower face, pinning the original eye/nose/jaw band.
 * All axes, signed front/back and dimensions are authored in rest metres.
 * This never depends on camera, hair visibility or paint atlas labels. */
export type VaultForm={lateralGain:number,foreheadGainMm:number,occiputGainMm:number,crownLowerMm:number,napeRiseMm:number};
export function vaultRest(x:number,y:number,z:number,low:number,high:number,p:VaultForm):[number,number,number]{
 const h=(y-low)/(high-low),vault=ramp(.37,.64,h),nape=ramp(.055,.24,h)*(1-ramp(.30,.62,h))*ramp(.016,.074,-z);
 return [x/(1+p.lateralGain*vault),y+.001*(p.crownLowerMm*ramp(.54,1,h)-p.napeRiseMm*nape),
 z-.001*vault*(p.foreheadGainMm*ramp(.032,.082,z)-p.occiputGainMm*ramp(.022,.069,-z))];
}
