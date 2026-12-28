import fs from 'node:fs/promises';import path from 'node:path';import {spawn} from 'node:child_process';import {fileURLToPath,pathToFileURL} from 'node:url';
const dir=path.dirname(fileURLToPath(import.meta.url));const profile=path.join(dir,'chromium-profile');await fs.mkdir(profile,{recursive:true});
const args=['--headless','--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--allow-file-access-from-files','--disable-background-networking','--disable-component-update','--disable-sync','--no-first-run','--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'];
const p=spawn('/usr/bin/chromium',args,{stdio:['ignore','ignore','ignore']});
const sleep=t=>new Promise(r=>setTimeout(r,t));let ws;let seq=0;
try{
 let active;for(let i=0;i<120;i++){try{active=await fs.readFile(path.join(profile,'DevToolsActivePort'),'utf8');break}catch{await sleep(250)}}if(!active)throw Error('no DevTools port');
 let tab=(await(await fetch('http://127.0.0.1:'+active.split('\n')[0]+'/json/list')).json()).find(t=>t.type==='page');if(!tab)throw Error('no page');
 ws=new WebSocket(tab.webSocketDebuggerUrl);await new Promise((ok,fail)=>{ws.addEventListener('open',ok,{once:true});ws.addEventListener('error',fail,{once:true})});
 const pending=new Map(),exceptions=[];ws.addEventListener('message',e=>{const x=JSON.parse(e.data);if(x.method==='Runtime.exceptionThrown')exceptions.push(x.params);if(x.id&&pending.has(x.id)){const [ok,fail]=pending.get(x.id);pending.delete(x.id);x.error?fail(Error(JSON.stringify(x.error))):ok(x.result)}});
 const cmd=(method,params={})=>new Promise((ok,fail)=>{const id=++seq;pending.set(id,[ok,fail]);ws.send(JSON.stringify({id,method,params}))});
 await cmd('Runtime.enable');await cmd('Page.enable');await cmd('Emulation.setDeviceMetricsOverride',{width:936,height:3891,deviceScaleFactor:1,mobile:false});await cmd('Page.navigate',{url:pathToFileURL(path.join(dir,'view.html')).href});
 let info;for(let i=0;i<240;i++){const x=await cmd('Runtime.evaluate',{expression:'window.__receipt||null',returnByValue:true});if(x.result.value){info=x.result.value;break}if(exceptions.length)throw Error(JSON.stringify(exceptions[0]));await sleep(500)}
 if(!info)throw Error('render timed out');const shape=(await cmd('Runtime.evaluate',{expression:'[document.querySelector("canvas").width,document.querySelector("canvas").height]',returnByValue:true})).result.value;
 const pic=await cmd('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,clip:{x:0,y:0,width:shape[0],height:shape[1],scale:1}});
 await fs.writeFile(path.join(dir,'actual-roundtrip.png'),Buffer.from(pic.data,'base64'));await fs.writeFile(path.join(dir,'actual-three-receipt.json'),JSON.stringify({...info,viewport:shape},null,2)+'\n');console.log('actual rows',info.rows.length,shape);
}finally{ws?.close();p.kill('SIGTERM')}
