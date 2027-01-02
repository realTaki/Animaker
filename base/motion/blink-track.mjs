// Original Animake offline clip driver. Seconds on the animation clock, not frame ticks.
// Shape, squeeze, and eyeball/cheek coupling belong to each rig.
export function makeBlinkTrack({seed, duration, meanOnsetGap, minOnsetGap, close, hold, reopen}) {
  const span = close + hold + reopen;
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff ||
      ![duration,meanOnsetGap,minOnsetGap,close,hold,reopen,span].every(Number.isFinite) ||
      duration < 0 || close <= 0 || hold < 0 || reopen <= 0 ||
      minOnsetGap < span || meanOnsetGap <= minOnsetGap ||
      duration / minOnsetGap > 100000)
    throw new RangeError('Invalid finite clip, seed, envelope, or onset gaps (seconds)');
  let state = seed, onset = 0;
  const starts = [];
  for (;;) {
    // Integer LCG; an open-unit variate avoids both singularity and zero residual.
    state = (Math.imul(1664525,state) + 1013904223) >>> 0;
    const u = (state + 0.5) / 4294967296;
    onset += minOnsetGap - (meanOnsetGap - minOnsetGap) * Math.log1p(-u);
    if (onset + span > duration) break;  // Never leave eyes partly closed at clip end.
    starts.push(onset);
  }
  const smooth = x => x <= 0 ? 0 : x >= 1 ? 1 : x*x*(3-2*x);
  function valueAt(seconds) {
    if (!Number.isFinite(seconds)) throw new RangeError('Expected finite clip time');
    if (seconds < 0 || seconds >= duration) return 0;
    let lo = 0, hi = starts.length;
    while (lo < hi) { const mid = (lo+hi) >>> 1; if (starts[mid] <= seconds) lo = mid+1; else hi = mid; }
    if (!lo) return 0;
    const t = seconds-starts[lo-1];
    if (t < close) return smooth(t/close);
    if (t <= close+hold) return 1;
    return 1-smooth((t-close-hold)/reopen);
  }
  return Object.freeze({starts:Object.freeze(starts), valueAt});
}
