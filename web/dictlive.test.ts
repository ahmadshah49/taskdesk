import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { findCut, peakIn, quietLevel, Resampler, StreamDictation } from './dictlive.ts';

// The pause rule is a copy of the desktop dictation's (electron/dictsegments.cjs): both must cut the same way.
const desktop = createRequire(import.meta.url)('../electron/dictsegments.cjs') as { quietLevel: typeof quietLevel; peakIn: typeof peakIn; findCut: typeof findCut };

/** A repeatable sequence of chunk levels: speech, pauses and noise. */
function speech(seed: number, n: number): number[] {
  let h = seed >>> 0;
  const out: number[] = [];
  let loud = true;
  for (let i = 0; i < n; i++) {
    h = (h * 1103515245 + 12345) >>> 0;
    if (h % 17 === 0) loud = !loud;
    out.push(loud ? 0.2 + ((h >>> 16) % 60) / 100 : ((h >>> 16) % 15) / 1000);
  }
  return out;
}

test('pauses are found exactly where the desktop dictation finds them', () => {
  for (let seed = 1; seed <= 300; seed++) {
    const peaks = speech(seed, 20 + (seed % 230));
    const level = quietLevel(Math.max(...peaks));
    assert.equal(level, desktop.quietLevel(Math.max(...peaks)));
    for (const start of [0, 10, 37])
      for (const min of [15, 40]) {
        assert.equal(findCut(peaks, start, peaks.length, level, { min }), desktop.findCut(peaks, start, peaks.length, level, { min }), `seed ${seed} start ${start} min ${min}`);
        assert.equal(peakIn(peaks, start, peaks.length), desktop.peakIn(peaks, start, peaks.length));
      }
  }
});

test('the resampler keeps the stream continuous across blocks', () => {
  const r = new Resampler(48000, 16000);
  let n = 0;
  for (let i = 0; i < 10; i++) n += r.push(new Float32Array(4096).fill(0.5)).length;
  assert.ok(Math.abs(n - (40960 * 16000) / 48000) <= 1, `samples ${n}`);
  const up = new Resampler(16000, 24000);
  let m = 0;
  for (let i = 0; i < 7; i++) m += up.push(new Float32Array(1600).fill(-0.2)).length;
  assert.ok(Math.abs(m - 16800) <= 2, `samples ${m}`);
});

// A fake service socket.
class FakeWs {
  binaryType = '';
  readyState = 1;
  sent: (string | ArrayBufferLike)[] = [];
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  onclose: ((ev: { code: number }) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  send(d: string | ArrayBufferLike | ArrayBufferView) {
    this.sent.push(typeof d === 'string' ? d : ArrayBuffer.isView(d) ? d.buffer : d);
  }
  close() {
    if (this.readyState === 3) return;
    this.readyState = 3;
    this.onclose?.({ code: 1000 });
  }
  say(m: Record<string, unknown>) {
    this.onmessage?.({ data: JSON.stringify(m) });
  }
  json() {
    return this.sent.filter((d): d is string => typeof d === 'string').map((d) => JSON.parse(d));
  }
  audioBytes() {
    return this.sent.filter((d) => typeof d !== 'string').reduce((n, d) => n + (d as ArrayBuffer).byteLength, 0);
  }
}

const RATE = 16000;
const block = (seconds: number, amp: number) => new Float32Array(Math.round(RATE * seconds)).fill(amp);

function stream() {
  const ws = new FakeWs();
  const live: string[] = [];
  const errors: string[] = [];
  const d = new StreamDictation({ open: () => ws, onText: (t) => live.push(t), onError: (m) => errors.push(m), endWaitMs: 50 });
  d.begin();
  return { d, ws, live, errors };
}

test('audio waits for ready, goes at the engine rate, and the words show as they come', async () => {
  const s = stream();
  s.d.push(block(0.5, 0.4), RATE);
  assert.equal(s.ws.audioBytes(), 0, 'nothing before the engine is ready');
  s.ws.say({ type: 'ready', rate: 24000 });
  // 0.5 s at 16 kHz in, 24 kHz PCM16 out: about 24000 bytes.
  assert.ok(Math.abs(s.ws.audioBytes() - 24000) <= 4, `bytes ${s.ws.audioBytes()}`);
  s.ws.say({ type: 'text', text: 'hello' });
  s.ws.say({ type: 'text', text: 'hello wor' });
  assert.deepEqual(s.live, ['hello', 'hello wor']);
  const done = s.d.finish();
  assert.deepEqual(s.ws.json().at(-1), { type: 'end' });
  s.ws.say({ type: 'done', text: 'Hello world.' });
  assert.equal(await done, 'Hello world.');
});

test('a pause after speech commits the turn, silence alone does not', () => {
  const s = stream();
  s.ws.say({ type: 'ready', rate: 16000 });
  s.d.push(block(2, 0.5), RATE);
  assert.equal(s.ws.json().filter((m) => m.type === 'commit').length, 0);
  s.d.push(block(0.6, 0), RATE);
  assert.equal(s.ws.json().filter((m) => m.type === 'commit').length, 1);
  s.d.push(block(0.6, 0), RATE);
  assert.equal(s.ws.json().filter((m) => m.type === 'commit').length, 1);
});

test('no streaming engine (the socket closes before ready): finish gives null, so the recording is transcribed', async () => {
  const s = stream();
  s.d.push(block(1, 0.5), RATE);
  s.ws.onclose?.({ code: 4404 });
  assert.equal(await s.d.finish(), null);
  assert.equal(s.ws.audioBytes(), 0);
});

test('the engine failing after the first words keeps what was heard', async () => {
  const s = stream();
  s.ws.say({ type: 'ready', rate: 16000 });
  s.ws.say({ type: 'text', text: 'half a sentence' });
  s.ws.say({ type: 'error', message: 'The speech service closed the connection.' });
  s.ws.close();
  assert.deepEqual(s.errors, ['The speech service closed the connection.']);
  assert.equal(await s.d.finish(), 'half a sentence');
});

test('cancel closes the socket and keeps nothing', async () => {
  const s = stream();
  s.ws.say({ type: 'ready', rate: 16000 });
  s.ws.say({ type: 'text', text: 'oops' });
  s.d.cancel();
  assert.equal(s.ws.readyState, 3);
  assert.equal(await s.d.finish(), null);
});
