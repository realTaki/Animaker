import {readFile,writeFile} from 'node:fs/promises';
import {embedChartPaint} from '../portable/embed-glb-pigment';
import {irisPaint,irisBrushForSide} from '../../base/drawing/iris-paint';
import profile from '../../reference/pilot/profile/pilot-fixed-orbit.json';
import {chartPaint} from '../../base/drawing/chart-strokes';
import ear from '../../reference/pilot/profile/pilot-ear-brush.json';
const [src,out]=process.argv.slice(2);
let eyes=await readFile(src);
const sides:('L'|'R'|undefined)[]=profile.irisBrush.headAlignedGlints?['L','R']:[undefined];
for(const side of sides){
 const brush=irisBrushForSide(profile.irisBrush,side??'L');
 eyes=embedChartPaint(eyes,n=>n.extras?.role==='Sclera and fixed iris'&&(!side||n.extras?.side===side),(x,y)=>irisPaint(x,y,profile.pigment,brush),512);
}
await writeFile(out,embedChartPaint(eyes,n=>n.name==='Face',chartPaint(ear.paths,ear.regions),256,1));
