import type {AnimeFaceProfile} from "../../../base/drawing/face-projection";
/** Pilot-specific calibration, based on the supplied blue-haired turnaround. */
export const PILOT_PROJECTION: AnimeFaceProfile = {
    eyeWindow: [0.035, 0.25, 0.40, 0.76],
    farEye: {
        insetMm: 10.6, widthGain: 0.17, heightLoss: 0.024, dropMm: 0.75,
        retireFrom: 0.53, retireBy: 0.64, retireOutMm: 30, retireWidthLoss: 0.28,
        silhouetteMargin: 0.02, exitMargin: 0.22,
    },
    nearEyeWidthGain: 0.055,
    lowerFace: {
        window: [0.008, 0.085, 0.40, 0.74],
        frontDepth: [12, 54], halfWidthMm: 75, depthOriginMm: 6,
        heights: [1399, 1410, 1455, 1480],
        chinBand: [1399, 1408, 1417, 1439],
        lateralMm: 0.7, forwardMm: 0.0, chinExtraLateralMm: 0.3, chinLiftMm: 0.3,
    },
    noseSpreadReduction: 0.50,
    mouth: { yMm: 1434.5, halfWidthMm: 10.9, curve: 0.0085, halfStrokeMm: 0.55 },
};
