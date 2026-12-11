// Real-time dictation: with a streaming engine on the service (Settings › Voice: OpenAI or xAI with a key; GET
// /api/dictate says `live`), the words show while the person speaks, not only after ✓. The page streams the microphone
// over a WebSocket (`/dictate-stream`, server/speech/stream.ts, which holds the provider's key); the service sends back
// the whole text heard so far whenever it changes. At ✓ the streamed text is the recording's text: voicetext.ts
// `dictate` cleans it up with the box around it and puts it in, as for a transcribed upload, so Send while it is still
// being written down works the same. Without a streaming engine (the socket closes with 4404, or it fails before any
// text) `finish` gives null and the recording is uploaded and transcribed as before.
//
// At each pause after enough speech the turn is committed, so the engine settles those words at once. The pause rule is
// electron/dictsegments.cjs's (the desktop dictation's), here in TypeScript for the page; web/dictlive.test.ts runs both
// on the same input.

export const CHUNK_MS = 100; // one entry of `peaks`: the loudest level of 100 ms of audio
const PAUSE_CHUNKS = 4; // 400 ms of quiet is a pause
const COMMIT_MIN = 15; // a turn is at least 1.5 s before a pause commits it

/** Below this level a chunk counts as quiet: relative to the loudest the person spoke so far. */
export function quietLevel(peak: number): number {
  return Math.max(0.02, peak * 0.12);
}

/** Loudest chunk in [from, to). */
export function peakIn(peaks: readonly number[], from: number, to: number): number {
  let p = 0;
  for (let i = Math.max(0, from); i < Math.min(to, peaks.length); i++) p = Math.max(p, peaks[i] ?? 1);
  return p;
}

/** Where the piece that starts at chunk `start` ends, given the chunks heard so far (`end`): the middle of the first
 *  pause after `min` chunks, or the quietest chunk once the piece is `max` long. -1: not yet. */
export function findCut(peaks: readonly number[], start: number, end: number, level: number, opts: { min?: number; max?: number; pause?: number } = {}): number {
  const min = opts.min ?? 40;
  const max = opts.max ?? 150;
  const pause = opts.pause ?? PAUSE_CHUNKS;
  let run = 0;
  for (let i = start; i < end; i++) {
    if ((peaks[i] ?? 1) < level) run++;
    else run = 0;
    const mid = i + 1 - Math.ceil(run / 2);
    // The pause must have speech before it in this piece: a piece of only silence waits for more.
    if (run >= pause && mid - start >= min && peakIn(peaks, start, i + 1 - run) >= level) return mid;
  }
  if (end - start < max) return -1;
  let best = -1;
  for (let i = start + min; i < end - 1; i++) if (best < 0 || (peaks[i] ?? 1) < peaks[best]) best = i;
  return best < 0 ? -1 : best + 1;
}

/** Float samples at any rate to 16-bit PCM at `to`, block by block: the position carries over between blocks, so the
 *  stream has no clicks at their edges. Each output sample is the mean of the input it stands for (a simple low-pass). */
export class Resampler {
  private carry = 0;
  private rest = new Float32Array(0);
  private from: number;
  private to: number;
  constructor(from: number, to: number) {
    this.from = from;
    this.to = to;
  }
  push(block: Float32Array): Int16Array {
    const all = concat([this.rest, block]);
    const step = this.from / this.to;
    const out: number[] = [];
    let pos = this.carry;
    while (pos + step <= all.length) {
      const a = Math.floor(pos);
      const b = Math.max(a + 1, Math.floor(pos + step));
      let sum = 0;
      for (let k = a; k < b; k++) sum += all[k];
      const v = Math.max(-1, Math.min(1, sum / (b - a)));
      out.push(v < 0 ? v * 0x8000 : v * 0x7fff);
      pos += step;
    }
    const keep = Math.floor(pos);
    this.rest = all.slice(keep);
    this.carry = pos - keep;
    return Int16Array.from(out);
  }
}

export type WebSocketLike = {
  binaryType: string;
  readyState: number;
  send(data: string | ArrayBufferLike | ArrayBufferView): void;
  close(code?: number): void;
  onmessage: ((ev: { data: unknown }) => void) | null;
  onclose: ((ev: { code: number }) => void) | null;
  onerror: ((ev: unknown) => void) | null;
};

export type StreamDeps = {
  /** Opens the service's live dictation socket (tests swap it). */
  open: () => WebSocketLike;
  /** The whole text heard so far, each time it changes. */
  onText: (text: string) => void;
  /** The service or the engine failed after it was set up: what the person reads under the box. */
  onError?: (message: string) => void;
  /** After the stop: how long the last words may take. */
  endWaitMs?: number;
};

/** One real-time dictation: feed it the microphone's blocks (`push`), then `finish` (the text, or null to transcribe the
 *  recording instead) or `cancel`. */
export class StreamDictation {
  private deps: StreamDeps;
  private ws: WebSocketLike | null = null;
  private rate = 0; // the engine's rate, from `ready`
  private resampler: Resampler | null = null;
  private held: { block: Float32Array; rate: number }[] = []; // audio before `ready`
  private text = '';
  private ended = false;
  private gone = false; // no streaming here (4404, or the socket failed before `ready`)
  private peaks: number[] = [];
  private peak = 0;
  private open: Float32Array[] = [];
  private cutChunk = 0;
  private done: ((text: string | null) => void) | null = null;
  private result: Promise<string | null>;

  constructor(deps: StreamDeps) {
    this.deps = deps;
    this.result = new Promise((r) => (this.done = r));
  }

  begin() {
    const ws = this.deps.open();
    this.ws = ws;
    ws.binaryType = 'arraybuffer';
    ws.onmessage = (ev) => {
      if (typeof ev.data !== 'string') return;
      let m: { type?: string; rate?: number; text?: string; message?: string };
      try {
        m = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (m.type === 'ready' && typeof m.rate === 'number') {
        this.rate = m.rate;
        for (const h of this.held.splice(0)) this.send(h.block, h.rate);
      } else if (m.type === 'text' && typeof m.text === 'string') {
        this.text = m.text;
        if (m.text) this.deps.onText(m.text);
      } else if (m.type === 'error' && m.message) this.deps.onError?.(m.message);
      else if (m.type === 'done') this.done?.(typeof m.text === 'string' ? m.text : this.text);
    };
    ws.onclose = () => {
      // Never ready (no streaming engine, or it failed at once): the recording is transcribed as before.
      if (!this.rate) {
        this.gone = true;
        this.held = [];
        return this.done?.(null);
      }
      this.done?.(this.text || null);
    };
    ws.onerror = () => {};
  }

  push(block: Float32Array, rate: number) {
    if (this.ended || this.gone) return;
    if (!this.rate) this.held.push({ block, rate });
    else this.send(block, rate);
    this.pauses(block, rate);
  }

  private send(block: Float32Array, rate: number) {
    if (!this.ws || this.ws.readyState !== 1) return;
    this.resampler ??= new Resampler(rate, this.rate);
    const pcm = this.resampler.push(block);
    if (pcm.length) this.ws.send(pcm.buffer);
  }

  // A pause after enough speech: the turn is committed, so the engine settles its words now.
  private pauses(block: Float32Array, rate: number) {
    this.open.push(block);
    const size = Math.round((rate * CHUNK_MS) / 1000);
    let all = concat(this.open);
    while (all.length >= size) {
      let p = 0;
      for (let i = 0; i < size; i++) p = Math.max(p, Math.abs(all[i]));
      this.peaks.push(p);
      this.peak = Math.max(this.peak, p);
      all = all.slice(size);
    }
    this.open = all.length ? [all] : [];
    const cut = findCut(this.peaks, this.cutChunk, this.peaks.length, quietLevel(this.peak), { min: COMMIT_MIN });
    if (cut >= 0) {
      this.cutChunk = this.peaks.length;
      if (this.rate && this.ws?.readyState === 1) this.ws.send(JSON.stringify({ type: 'commit' }));
    }
  }

  /** The microphone stopped: the last words, then the whole text; null when nothing streamed here (transcribe the
   *  recording instead). */
  async finish(): Promise<string | null> {
    if (this.ended) return null;
    this.ended = true;
    if (this.gone) return null;
    if (this.ws?.readyState === 1 && this.rate) this.ws.send(JSON.stringify({ type: 'end' }));
    else if (!this.rate) {
      // Not connected yet: no streamed text to wait for.
      this.ws?.close();
      return null;
    }
    const wait = new Promise<'late'>((r) => setTimeout(() => r('late'), (this.deps.endWaitMs ?? 10_000) + 1000));
    const got = await Promise.race([this.result, wait]);
    this.ws?.close();
    if (got === 'late') return this.text.trim() || null;
    return got === null ? null : got.trim();
  }

  /** × or esc: nothing is kept. */
  cancel() {
    if (this.ended) return;
    this.ended = true;
    this.ws?.close();
    this.done?.(null);
  }
}

/** The service's live dictation socket on this page's own host. */
export function openStream(): WebSocketLike {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return new WebSocket(`${proto}//${location.host}/dictate-stream`) as unknown as WebSocketLike;
}

function concat(parts: readonly Float32Array[]): Float32Array {
  const n = parts.reduce((s, p) => s + p.length, 0);
  if (parts.length === 1) return parts[0];
  const out = new Float32Array(n);
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}
