import {Sculpt} from "../../base/model/sculpt";
import {shadeIn} from "../../base/model/contact-shade";
import {CLOTH,GEAR,tone} from "../../base/drawing/paint-kinds";
import {createToonMaterial,toonFragment,plainPaint,defaultToonPalette} from "../../base/drawing/toon-program";
import {illustratedFill} from "../../base/drawing/illustration";
import {Color} from "three";
function plane(height:number,size:number,kind:number){const s=new Sculpt([]);s.position.push(-size,height,-size,-size,height,size,size,height,size,size,height,-size);s.index.push(0,1,2,0,2,3);for(let i=0;i<4;i++){s.normal.push(0,1,0);s.alpha.push(tone(kind,.65));}return s;}
const clear=plane(0,.005,CLOTH),pull=plane(0,.005,CLOTH),distant=plane(0,.005,CLOTH),hard=plane(0,.005,CLOTH),canopy=plane(.008,.05,CLOTH);
await shadeIn([{sculpt:clear,power:1}],[]);
await shadeIn([{sculpt:pull,power:1}],[{sculpt:canopy,power:1}]);
await shadeIn([{sculpt:distant,power:1}],[{sculpt:plane(.12,.05,CLOTH),power:1}]);
await shadeIn([{sculpt:hard,power:1}],[{sculpt:plane(.008,.05,GEAR),power:1}]);
if(clear.alpha.some((a,i)=>Math.abs(a-tone(CLOTH,.65))>1e-8||pull.alpha[i]>=a-.03||Math.abs(distant.alpha[i]-a)>1e-8||Math.abs(hard.alpha[i]-a)>1e-8))throw Error("Contact shade fixture failed");
const normal=toonFragment(plainPaint);
const custom=toonFragment(plainPaint,{beforeOutput:"c=c*0.8;"},{...defaultToonPalette,skin:[.5,.6,.7]});
if(normal===custom||!custom.includes("vec3(0.500000,0.600000,0.700000)")||!custom.includes("c=c*0.8;"))throw Error("Custom shader material lost profile/hook");
if(!createToonMaterial().lights||illustratedFill(new Color("red"),[.7,.8,.9]).customProgramCacheKey()!=="0.7-0.8-0.9")throw Error("Material factory contract");
console.log("No-Clay contact shade: near canopy darkens",clear.alpha[0],pull.alpha[0],"; far/empty/gear trim unchanged. Palette and injection hooks passed.");
