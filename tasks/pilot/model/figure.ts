import {createBody} from "../../../base/model/body";
import {bodyProfile} from "../profile/body";
export type {Figure} from "../../../base/model/body";
export {LEG,bodyProfile} from "../profile/body";
export const {trunk,girth,rim,figureOf,flesh}=createBody(bodyProfile);
