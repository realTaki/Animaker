// Own isolated loopback-only local headless Chrome session, no browsing/user profile.
import {readFileSync,writeFileSync,existsSync} from 'node:fs';
import {createHash} from 'node:crypto';
const [root,out,expectedFile,expectedGroom,warg,harg,expectedHead]=process.argv.slice(2);const width=Number(warg??1770),height=Number(harg??1870);if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1)throw Error('invalid raster size');if(!expectedFile||!expectedGroom)throw Error('Exact isolated target URL and expected GLB SHA required');const wait=ms=>new Promise(r=>setTimeout(r,ms));
let port;
for(let i=0;i<100;i++){const p=root+'/DevToolsActivePort';if(existsSync(p)){port=readFileSync(p,'utf8').split('\n')[0];break}await wait(300)}
if(!port)throw Error('Local isolated Chrome did not expose readiness');
let target;
for(let i=0;i<100;i++){try{target=(await(await fetch('http://127.0.0.1:'+port+'/json/list')).json()).find(x=>x.type==='page'&&x.url===expectedFile);if(target)break}catch{}await wait(300)}
if(!target)throw Error('Local model viewer not found');
const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});let n=0;const pending=new Map();
ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id&&pending.has(d.id)){const [ok,bad]=pending.get(d.id);pending.delete(d.id);d.error?bad(Error(JSON.stringify(d.error))):ok(d.result)}};
const call=(method,params={})=>new Promise((ok,bad)=>{const id=++n;pending.set(id,[ok,bad]);ws.send(JSON.stringify({id,method,params}))});
await call('Page.enable');await call('Runtime.enable');
let state;
for(let i=0;i<125;i++){const a=await call('Runtime.evaluate',{expression:"JSON.stringify({title:document.title,status:document.body?.dataset?.status,canvas:!!document.querySelector('canvas'),canvasW:document.querySelector('canvas')?.width,canvasH:document.querySelector('canvas')?.height,url:location.href})",returnByValue:true});state=JSON.parse(a.result.value);if(state.title==='READY'||state.title==='ERROR')break;await wait(400)}
console.log(state);if(state.title!=='READY'||state.url!==expectedFile||state.canvasW!==width||state.canvasH!==height)throw Error('Actual model GLTF loader did not reach READY: '+JSON.stringify(state))
const payload=await call('Runtime.evaluate',{expression:"document.querySelector('#groom').textContent.trim()",returnByValue:true});const hash=createHash('sha256').update(Buffer.from(payload.result.value,'base64')).digest('hex');if(hash!==expectedGroom)throw Error('Actual current GLB mismatch '+hash);console.log('verified loaded DOM GLB SHA',hash);if(expectedHead){const hp=await call('Runtime.evaluate',{expression:"document.querySelector('#head').textContent.trim()",returnByValue:true});const hh=createHash('sha256').update(Buffer.from(hp.result.value,'base64')).digest('hex');if(hh!==expectedHead)throw Error('Actual head payload mismatch '+hh);console.log('verified loaded head GLB SHA',hh)}const r=await call('Runtime.evaluate',{expression:'JSON.stringify(window.__receipt)',returnByValue:true});writeFileSync(out.replace(/\.png$/, '-receipt.json'),JSON.stringify(JSON.parse(r.result.value),null,2)+'\n');const q=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,clip:{x:0,y:0,width,height,scale:1}});writeFileSync(out,Buffer.from(q.data,'base64'));console.log('actual screenshot SHA',createHash('sha256').update(Buffer.from(q.data,'base64')).digest('hex'));ws.send(JSON.stringify({id:++n,method:'Browser.close',params:{}}));await wait(300);ws.close();
