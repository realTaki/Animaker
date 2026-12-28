import {readFileSync,writeFileSync,existsSync} from 'node:fs';
import {createHash} from 'node:crypto';
const [profile,out,expectedFile,manifest]=process.argv.slice(2),expected=JSON.parse(readFileSync(manifest,'utf8'));
const wait=ms=>new Promise(r=>setTimeout(r,ms)),sha=b=>createHash('sha256').update(b).digest('hex');let port;
for(let i=0;i<100;i++){const p=profile+'/DevToolsActivePort';if(existsSync(p)){port=readFileSync(p,'utf8').split('\n')[0];break}await wait(300)}
if(!port)throw Error('No isolated CDP readiness');
let target;for(let i=0;i<100;i++){try{target=(await(await fetch('http://127.0.0.1:'+port+'/json/list')).json()).find(x=>x.type==='page'&&x.url===expectedFile);if(target)break}catch{}await wait(300)}
if(!target)throw Error('exact local viewer not found');
const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});let n=0;const pending=new Map();
ws.onmessage=e=>{const a=JSON.parse(e.data);if(a.id&&pending.has(a.id)){const [r,j]=pending.get(a.id);pending.delete(a.id);a.error?j(Error(JSON.stringify(a.error))):r(a.result)}};
const call=(method,params={})=>new Promise((r,j)=>{let i=++n;pending.set(i,[r,j]);ws.send(JSON.stringify({id:i,method,params}))});await call('Page.enable');await call('Runtime.enable');
let state;
for(let i=0;i<125;i++){const z=await call('Runtime.evaluate',{expression:"JSON.stringify({title:document.title,status:document.body?.dataset?.status,w:document.querySelector('canvas')?.width,h:document.querySelector('canvas')?.height,url:location.href})",returnByValue:true});state=JSON.parse(z.result.value);if(state.title==='READY'||state.title==='ERROR')break;await wait(400)}
if(state.title!=='READY'||state.url!==expectedFile||state.w!==1760||state.h!==1320)throw Error('wrong actual viewer '+JSON.stringify(state));
const verified={};for(const id of ['A','B','C']){
 const x=await call('Runtime.evaluate',{expression:`document.querySelector('#${id}').textContent.trim()`,returnByValue:true});const hash=sha(Buffer.from(x.result.value,'base64'));if(hash!==expected[id])throw Error('actual loaded SHA mismatch '+id);verified[id]=hash
}
const q=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,clip:{x:0,y:0,width:1760,height:1320,scale:1}});const b=Buffer.from(q.data,'base64');writeFileSync(out,b);
console.log(JSON.stringify({state,actual_loaded_glb_sha256:verified,actual_png_sha256:sha(b)},null,2));ws.send(JSON.stringify({id:++n,method:'Browser.close',params:{}}));await wait(300);ws.close();
