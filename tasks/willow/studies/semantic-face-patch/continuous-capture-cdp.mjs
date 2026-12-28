// Own isolated loopback-only local headless Chrome session, no browsing/user profile.
import {readFileSync,writeFileSync,existsSync} from 'node:fs';
import {createHash} from 'node:crypto';
const [root,out,expectedFile,expectedOld,expectedNew]=process.argv.slice(2);if(!expectedFile||!expectedOld||!expectedNew)throw Error('Exact isolated target URL and both expected GLB SHAs required');const wait=ms=>new Promise(r=>setTimeout(r,ms));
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
for(let i=0;i<125;i++){const a=await call('Runtime.evaluate',{expression:"JSON.stringify({title:document.title,status:document.body?.dataset?.status,canvas:!!document.querySelector('canvas'),width:document.querySelector('canvas')?.width,height:document.querySelector('canvas')?.height,url:location.href})",returnByValue:true});state=JSON.parse(a.result.value);if(state.title==='READY'||state.title==='ERROR')break;await wait(400)}
console.log(state);if(state.title!=='READY'||state.url!==expectedFile||state.width!==1680||state.height!==1400)throw Error('Actual model GLTF loader did not reach READY: '+JSON.stringify(state))
for(const [id,expected] of [['old',expectedOld],['new',expectedNew]]){const payload=await call('Runtime.evaluate',{expression:"document.querySelector('#"+id+"').textContent.trim()",returnByValue:true});const hash=createHash('sha256').update(Buffer.from(payload.result.value,'base64')).digest('hex');if(hash!==expected)throw Error('Actual current GLB mismatch '+id+' '+hash);console.log('verified loaded DOM GLB SHA',id,hash);}const q=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,clip:{x:0,y:0,width:1680,height:1400,scale:1}});writeFileSync(out,Buffer.from(q.data,'base64'));console.log('actual screenshot SHA',createHash('sha256').update(Buffer.from(q.data,'base64')).digest('hex'));ws.send(JSON.stringify({id:++n,method:'Browser.close',params:{}}));await wait(300);ws.close();
