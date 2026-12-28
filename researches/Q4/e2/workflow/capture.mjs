import {readFileSync,existsSync,writeFileSync} from 'node:fs';
const [root,out,uri,sha,W,H]=process.argv.slice(2);const wait=t=>new Promise(r=>setTimeout(r,t));let port,target;
for(let i=0;i<100;i++){if(existsSync(root+'/DevToolsActivePort')){port=readFileSync(root+'/DevToolsActivePort','utf8').split('\n')[0];break}await wait(300)}
for(let i=0;i<100;i++){try{target=(await(await fetch('http://127.0.0.1:'+port+'/json/list')).json()).find(x=>x.type==='page'&&x.url===uri);if(target)break}catch{}await wait(300)}
if(!target)throw Error('exact own target missing');const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});let n=0;const pending=new Map();
ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id&&pending.has(d.id)){const [ok,bad]=pending.get(d.id);pending.delete(d.id);d.error?bad(Error(JSON.stringify(d.error))):ok(d.result)}};
const call=(method,params={})=>new Promise((ok,bad)=>{const id=++n;pending.set(id,[ok,bad]);ws.send(JSON.stringify({id,method,params}))});
await call('Page.enable');await call('Runtime.enable');let q;
for(let i=0;i<250;i++){q=await call('Runtime.evaluate',{expression:'document.title',returnByValue:true});if(['READY','ERROR'].includes(q.result.value))break;await wait(400)}
if(q?.result.value!=='READY')throw Error('actual render failed '+q?.result.value+' '+(await call('Runtime.evaluate',{expression:'document.body.innerText',returnByValue:true})).result.value)
const rec=JSON.parse((await call('Runtime.evaluate',{expression:'JSON.stringify(window.receipt)',returnByValue:true})).result.value);
if(rec.sourceSha256!==sha)throw Error('actual GLB mismatch');
writeFileSync(out+'.json',JSON.stringify(rec,null,2)+'\n');
const img=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,clip:{x:0,y:0,width:+W,height:+H,scale:1}});writeFileSync(out+'.png',Buffer.from(img.data,'base64'));
ws.send(JSON.stringify({id:++n,method:'Browser.close',params:{}}));await wait(300);ws.close();
