import {buildHeadStudy,neutralHead} from '../../scratch/willow/model/head';
const g=neutralHead();console.log('head positions',g.getAttribute('position').count,'triangles',g.index!.count/3);
const h=await buildHeadStudy();let n=0;h.traverse(()=>n++);console.log('parts',n);
