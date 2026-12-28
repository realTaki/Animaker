import {textureCatalog} from "../../../base/web/runtime";
export {task,setAnimationMarkers} from "../../../base/web/runtime";
import clear from "../texture/clear.png";
import coat from "../texture/coat.png";
import legs from "../texture/legs.png";

const sheets = new Map([
    ["clear", clear],
    ["coat", coat],
    ["legs", legs],
]);
export const {assets,readyTextures}=textureCatalog(sheets);
