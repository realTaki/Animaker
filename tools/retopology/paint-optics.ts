import {readFile,writeFile} from 'node:fs/promises';
import {embedChartPaint} from '../portable/embed-glb-pigment';
import {irisPaint} from '../../base/drawing/iris-paint';
import profile from '../../reference/pilot/profile/pilot-fixed-orbit.json';
import {chartPaint} from '../../base/drawing/chart-strokes';
import ear from '../../reference/pilot/profile/pilot-ear-brush.json';
const [src,out]=process.argv.slice(2);
const eyes=embedChartPaint(await readFile(src),n=>n.extras?.role==='Sclera and fixed iris',(x,y)=>irisPaint(x,y,profile.pigment,profile.irisBrush),512);
await writeFile(out,embedChartPaint(eyes,n=>n.name==='Face',chartPaint(ear.paths,ear.regions),256,1));
