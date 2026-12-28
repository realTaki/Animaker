import {readFileSync,writeFileSync,existsSync} from 'node:fs';
import {createHash} from 'node:crypto';
const [profile,url,out,sha]=process.argv.slice(2),wait=ms=>new Promise(r=>setTimeout(r,ms));
let port;
for(let i=0;i<120;i++){const p=profile+'/DevToolsActivePort';if(existsSync(p)){port=readFileSync(p,'utf8').split('\n')[0];break}await wait(300)}if(!port)throw Error('local headless not ready');
let target;for(let i=0;i<120;i++){try{target=(await(await fetch('http://127.0.0.1:'+port+'/json/list')).json()).find(x=>x.type==='page'&&x.url===url);if(target)break}catch{}await wait(300)}
if(!target)throw Error('exact page not ready');
const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});let seq=0;const pending=new Map();ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id&&pending.has(d.id)){const [ok,bad]=pending.get(d.id);pending.delete(d.id);d.error?bad(Error(JSON.stringify(d.error))):ok(d.result)}};
const call=(method,params={})=>new Promise((ok,bad)=>{const id=++seq;pending.set(id,[ok,bad]);ws.send(JSON.stringify({id,method,params}))});
await call('Runtime.enable');let r;
for(let i=0;i<120;i++){const q=await call('Runtime.evaluate',{expression:'JSON.stringify({title:document.title,receipt:window.receipt,error:window.captureError})',returnByValue:true});r=JSON.parse(q.result.value);if(r.title==='READY'||r.title==='ERROR')break;await wait(300)}
if(r.title!=='READY'||r.receipt.sha!==sha)throw Error(JSON.stringify(r));
const q=await call('Runtime.evaluate',{expression:'window.capture()',returnByValue:true});const img=Buffer.from(q.result.value.split(',')[1],'base64');writeFileSync(out,img);writeFileSync(out+'.json',JSON.stringify({...r.receipt,actualPNG: createHash('sha256').update(img).digest('hex')},null,2));console.log(r.receipt);ws.send(JSON.stringify({id:++seq,method:'Browser.close',params:{}}));await wait(300);ws.close();
