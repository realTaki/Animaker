import type {EyePaintStyle} from "../../../base/drawing/view-eye";
/** Color in display RGB, brush widths in head drawing units. */
import lidDrawing from "./pilot-lid-drawing.json";
export const pilotEyeStyle:EyePaintStyle={
 lidDrawing:lidDrawing.front,profileLid:lidDrawing.profile,sclera:[.975,.978,.99],scleraShade:[.70,.71,.78],upperInk:[.081,.061,.083],lowerInk:[.54,.44,.42],
 limbusCore:[.064,.087,.19],irisScale:[10.4,13.1],coreStrength:.84,
 shine:[-.43,.42,.15,.115],gleam:[.48,-.44,.09,.056],wingMm:4.9,lowerWeight:.45,nasalRiseMm:4.6,wingDropMm:4.0,
 // The original Pilot ink: outer canthus points inward to the lower lid.
 wingContour:[[-.14,.29],[-.055,.255],[.036,.208],[.105,.148],[.165,.078],[.101,-.014],[.042,-.128],[-.012,-.216],[-.053,-.322],[-.095,-.408],[-.077,-.286],[-.047,-.178],[-.021,-.089],[0,0],[-.051,.036],[-.14,.086]],
 lowerPool:{color:[.65,.86,1.0],amount:.70,glintStrength:.76},lowerLashes:[{t:.78,span:.95,drop:1.30,width:.34},{t:.87,span:1.12,drop:1.08,width:.32}]
};
