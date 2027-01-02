import assert from 'node:assert/strict';
import {test} from 'node:test';
import {makeBlinkTrack} from '../../base/motion/blink-track.mjs';
const cfg = {duration:60, seed:731, meanOnsetGap:3, minOnsetGap:.5, close:.07, hold:.03, reopen:.12};
test('same seed, different seed, reproducible sequence', () => {
  const t=makeBlinkTrack(cfg);
  assert.deepEqual(t.starts,makeBlinkTrack(cfg).starts);
  assert.notDeepEqual(t.starts,makeBlinkTrack({...cfg,seed:732}).starts);
  assert.ok(t.starts.length>1);
  assert.ok(Math.abs(t.starts[0]-2.3316375827298588)<1e-10);
});
test('envelope closes and reopens without overlapping or truncation', () => {
  const t=makeBlinkTrack(cfg), d=cfg.close+cfg.hold+cfg.reopen;
  let previous=0;
  for (const s of t.starts) {
    assert.ok(s-previous>=cfg.minOnsetGap && s+d<=cfg.duration); previous=s;
    assert.equal(t.valueAt(s),0); assert.equal(t.valueAt(s+cfg.close+cfg.hold/2),1);
    assert.ok(t.valueAt(s+d)<1e-12);
  }
  for(let i=-20;i<=61000;i++){const v=t.valueAt(i/1000);assert.ok(v>=0&&v<=1);}
  assert.equal(t.valueAt(cfg.duration),0);
});
test('identical overlapping 30/60/120fps timestamps; seek, skip, and reverse', () => {
  const t=makeBlinkTrack(cfg);
  const a=Array.from({length:1801},(_,i)=>t.valueAt(i/30));
  for(const fps of [60,120]) {
    const other=makeBlinkTrack(cfg);
    for(let i=0;i<=60*fps;i++) {
      const v=other.valueAt(i/fps);
      if(i%(fps/30)===0) assert.equal(v,a[i/(fps/30)]);
    }
  }
  for(const i of [1800,300,301,5,0,114,1000]) assert.equal(t.valueAt(i/30),a[i]);
});
test('short clips, bad parameter values and invalid query',()=>{
  assert.deepEqual(makeBlinkTrack({...cfg,duration:.04}).starts,[]);
  for(const fix of [{meanOnsetGap:.4},{minOnsetGap:.12},{close:0},{duration:Infinity},{seed:1.5},{hold:-1}])
    assert.throws(()=>makeBlinkTrack({...cfg,...fix}),RangeError);
  assert.throws(()=>makeBlinkTrack(cfg).valueAt(NaN),RangeError);
});
