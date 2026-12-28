// Local headless Chrome fixture, isolated user data, no network page dependencies.
import {readFileSync,writeFileSync,existsSync} from 'node:fs';
const [profile,out,uri,width,height,oldHash,newHash,rig]=process.argv.slice(2);const wait=ms=>new Promise(r=>setTimeout(r,ms));let port,target;
for(let i=0;i<100;i++){const p=profile+'/DevToolsActivePort';if(existsSync(p)){port=readFileSync(p,'utf8').split('\n')[0];break}await wait(300)}
if(!port)throw Error('no isolated Chrome readiness');
for(let i=0;i<100;i++){try{target=(await(await fetch('http://127.0.0.1:'+port+'/json/list')).json()).find(x=>x.type==='page'&&x.url===uri);if(target)break}catch{}await wait(300)}
if(!target)throw Error('exact local page not found');
const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});let n=0;const pending=new Map();ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id&&pending.has(d.id)){const [ok,bad]=pending.get(d.id);pending.delete(d.id);d.error?bad(Error(JSON.stringify(d.error))):ok(d.result)}};
const call=(method,params={})=>new Promise((ok,bad)=>{const id=++n;pending.set(id,[ok,bad]);ws.send(JSON.stringify({id,method,params}))});
await call('Page.enable');await call('Runtime.enable');let q;
for(let i=0;i<250;i++){q=await call('Runtime.evaluate',{expression:'document.title',returnByValue:true});if(['READY','ERROR'].includes(q.result.value))break;await wait(400)}
if(q?.result.value!=='READY'){let e=await call('Runtime.evaluate',{expression:'document.body.innerText',returnByValue:true});throw Error('stock page '+q?.result.value+' '+e.result.value)}
const a=await call('Runtime.evaluate',{expression:'JSON.stringify(window.receipt)',returnByValue:true});const rec=JSON.parse(a.result.value);if(rec.sourceHash!==oldHash||rec.outputHash!==newHash)throw Error('raw source/converted GLB hash mismatch');
writeFileSync(out+'/stock-'+(rig==='yes'?'rig':'head')+'-readback.json',JSON.stringify(rec,null,2)+'\n');
if(rig!=='yes'){const shot=async name=>{const q=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,clip:{x:0,y:0,width:+width,height:+height,scale:1}});writeFileSync(out+'/'+name+'.png',Buffer.from(q.data,'base64'));};await shot('stock');await call('Runtime.evaluate',{expression:'window.redraw()',returnByValue:true});await shot('stock-repeat')}
ws.send(JSON.stringify({id:++n,method:'Browser.close',params:{}}));await wait(300);ws.close();
