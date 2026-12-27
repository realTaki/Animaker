import type {BufferGeometry} from 'three';
import {alignBrushToMargin} from '../../../base/model/brush-margin';
import {seatProjectedMotion} from '../../../base/model/projected-clearance';
import fit from '../profile/pilot-fixed-orbit.json';
/** The first row is the upper lid's real free edge. Direction is supplied by
 * the semantic eye side, not inferred from a world-coordinate magnitude. */
export function seatTarsalBrush(pen:BufferGeometry,lid:BufferGeometry,side:'L'|'R') {
 const s=fit.upperMargin;
 alignBrushToMargin(pen,lid,{horizontal:0,vertical:1,horizontalSign:side==='L'?1:-1,
   rim:Array.from({length:s.lidRingVertices},(_,i)=>i),maximumPull:s.maxMm*.001,
   underlap:s.underlapMm*.001,upperFollow:s.upperFollow,fade:s.fade as [number,number,number,number],stations:180});
 return seatProjectedMotion(pen,lid,fit.restInkContact);
}
