// Fresh own profile, local headless browser only. No external browsing.
import {readFileSync,writeFileSync,existsSync} from 'node:fs';
const [profile,url,out]=process.argv.slice(2);const sleep=ms=>new Promise(r=>setTimeout(r,ms));
let port;for(let i=0;i<120;i++){let f=profile+'/DevToolsActivePort';if(existsSync(f)){port=readFileSync(f,'utf8').split('\n')[0];break;}await sleep(250)}
if(!port)throw Error('No isolated DevTools port');let target;
for(let i=0;i<120;i++){try{target=(await(await fetch('http://127.0.0.1:'+port+'/json/list')).json()).find(x=>x.type==='page'&&x.url===url);if(target)break}catch{}await sleep(250)}
if(!target)throw Error('Expected isolated local page not found');
const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});
let counter=0;const pending=new Map();
ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id&&pending.has(d.id)){const [ok,err]=pending.get(d.id);pending.delete(d.id);d.error?err(Error(JSON.stringify(d.error))):ok(d.result)}};
const call=(method,params={})=>new Promise((r,j)=>{const id=++counter;pending.set(id,[r,j]);ws.send(JSON.stringify({id,method,params}))});
await call('Runtime.enable');let state;
for(let i=0;i<150;i++){const x=await call('Runtime.evaluate',{expression:'JSON.stringify({url:location.href,title:document.title,receipt:document.body?.dataset.receipt,error:document.body?.dataset.error})',returnByValue:true});state=JSON.parse(x.result.value);if(['READY','ERROR'].includes(state.title))break;await sleep(300)}
if(state.url!==url||state.title!=='READY')throw Error(JSON.stringify(state));
writeFileSync(out,JSON.stringify({stockThree:'0.179.1 GLTFLoader',actual:JSON.parse(state.receipt)},null,2));
console.log(Object.keys(JSON.parse(state.receipt)).length+' exact normal-only GLBs reloaded.');
ws.send(JSON.stringify({id:++counter,method:'Browser.close'}));await sleep(300);ws.close();
