import {buildAuthoredHead,authoredLowCage,authoredHeadInventory} from '../../scratch/willow/model/authored-head';
const cage=authoredLowCage(),data=authoredHeadInventory();
console.log('actual authored low positions',cage.vertices.length,'high positions',data.highVertexIds.length);
const h=buildAuthoredHead();let n=0;h.traverse(()=>n++);console.log('parts',n);
