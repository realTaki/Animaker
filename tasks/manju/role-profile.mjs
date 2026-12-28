// Single formal Manju head profile captured from the independently accepted
// R77 model. Legacy control combinations remain only construction studies.
export const MANJU_AUTHORING_PROFILE=Object.freeze({withMouth:true,withEars:true,earOffset:Object.freeze([.038,-.020]),earFork:1,earRetopo:true,faceSculpt:'balanced',eyeSculpt:'faceted',eyeInkStudy:'faceted',earLobeStudy:'rim',earInkStudy:'topology',cheekStudy:true,jawStudy:true,neckToneStudy:'short',jawInkStudy:true});
export const MANJU_POSE_CONTROLS=Object.freeze({neutral:Object.freeze({eyeOpen:1,mouthOpen:1}),blinkHalf:Object.freeze({eyeOpen:.28,mouthOpen:1}),blinkNear:Object.freeze({eyeOpen:.10,mouthOpen:1}),mouthSmall:Object.freeze({eyeOpen:1,mouthOpen:1.4}),mouthWide:Object.freeze({eyeOpen:1,mouthOpen:2})});
export function isManjuAuthoringProfile(cfg){return Object.entries(MANJU_AUTHORING_PROFILE).every(([k,v])=>Array.isArray(v)?Array.isArray(cfg[k])&&v.length===cfg[k].length&&v.every((x,i)=>x===cfg[k][i]):v===cfg[k])}
