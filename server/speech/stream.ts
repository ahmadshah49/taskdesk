// Live dictation over a WebSocket (`/dictate-stream`, the page's StreamDictation in web/dictlive.ts): the words come
// back while the person speaks, not after each piece. The page sends the microphone as 16-bit mono PCM at the rate the
// `ready` message names; this service relays it to the person's streaming speech to text and sends back the whole text
// heard so far whenever it changes. The provider's key stays here: the page never sees it (the providers say to proxy
// their WebSocket through a backend for exactly that).
//
// Engines (liveEngine in server/dictate.ts picks one; none: the page dictates piece by piece via POST /api/dictate):
// - OpenAI Realtime transcription: wss://api.openai.com/v1/realtime?intent=transcription, `session.update` with
//   session.type "transcription", 24 kHz PCM as base64 in `input_audio_buffer.append`, `gpt-live-transcribe` with
//   delay "low" and no server VAD (the model has none): the page commits at its pauses (`commit`) and at the end.
//   Text: `conversation.item.input_audio_transcription.delta` per item, `.completed` replaces it with the final text.
// - xAI speech to text: wss://api.x.ai/v1/stt with the settings as query parameters, 16 kHz PCM as binary frames,
//   `interim_results=true`. Text: `transcript.partial` (is_final locks a chunk), `audio.done` ends it, `transcript.done`
//   carries the whole text.
//
// Page protocol. Page → service: binary PCM16 frames; {"type":"commit"} at a pause; {"type":"end"} at the stop.
// Service → page: {"type":"ready","rate":24000}; {"type":"text","text":"…"}; {"type":"done","text":"…"};
// {"type":"error","message":"…"}. Tests: server/speech/stream.test.ts (a fake provider).
import WebSocket from 'ws';

export type LiveProvider = 'openai' | 'xai';
/** The audio rate each engine takes (the page resamples to it). */
export const LIVE_RATE: Record<LiveProvider, number> = { openai: 24000, xai: 16000 };
const OPENAI_MODEL = () => process.env.TASKDESK_LIVE_STT_MODEL || 'gpt-live-transcribe';
const XAI_MODEL = () => process.env.TASKDESK_LIVE_XAI_MODEL || 'grok-voice-transcribe-2.0';
// The addresses can be changed only by whoever sets the service's environment (tests point them at a fake provider).
const OPENAI_URL = () => process.env.TASKDESK_LIVE_OPENAI_URL || 'wss://api.openai.com/v1/realtime?intent=transcription';
const XAI_URL = () => process.env.TASKDESK_LIVE_XAI_URL || 'wss://api.x.ai/v1/stt';
/** A dictation ends by itself after this long. */
const MAX_MS = 15 * 60_000;
/** After the stop: how long to wait for the last words. */
const END_WAIT_MS = 8000;

/** OpenAI's text: one entry per audio turn (item), in the order they came, the delta text until the final one. Pure. */
export class OpenAiText {
  private order: string[] = [];
  private text = new Map<string, string>();
  private done = new Set<string>();
  private see(id: string) {
    if (!this.text.has(id)) {
      this.order.push(id);
      this.text.set(id, '');
    }
  }
  /** One event from OpenAI; true when the text changed. */
  take(ev: { type?: string; item_id?: string; delta?: string; transcript?: string }): boolean {
    const id = typeof ev.item_id === 'string' ? ev.item_id : null;
    if (!id) return false;
    if (ev.type === 'input_audio_buffer.committed') return void this.see(id), false;
    if (ev.type === 'conversation.item.input_audio_transcription.delta' && typeof ev.delta === 'string') {
      this.see(id);
      this.text.set(id, this.text.get(id) + ev.delta);
      return ev.delta.length > 0;
    }
    if (ev.type === 'conversation.item.input_audio_transcription.completed') {
      this.see(id);
      this.done.add(id);
      const before = this.text.get(id);
      this.text.set(id, typeof ev.transcript === 'string' ? ev.transcript : (before ?? ''));
      return before !== this.text.get(id);
    }
    if (ev.type === 'conversation.item.input_audio_transcription.failed') {
      this.see(id);
      this.done.add(id);
    }
    return false;
  }
  full(): string {
    return joinParts(this.order.map((id) => this.text.get(id) ?? ''));
  }
  /** Every turn heard so far has its final text. */
  settled(): boolean {
    return this.order.every((id) => this.done.has(id));
  }
}

/** xAI's text: the locked chunks (is_final) and the newest interim text after them. Pure. */
export class XaiText {
  private locked: string[] = [];
  private interim = '';
  private final: string | null = null;
  take(ev: { type?: string; text?: string; is_final?: boolean }): boolean {
    const before = this.full();
    if (ev.type === 'transcript.partial' && typeof ev.text === 'string') {
      if (ev.is_final) {
        this.locked.push(ev.text);
        this.interim = '';
      } else this.interim = ev.text;
    } else if (ev.type === 'transcript.done') this.final = typeof ev.text === 'string' ? ev.text : this.full();
    return this.full() !== before;
  }
  full(): string {
    return this.final ?? joinParts([...this.locked, this.interim]);
  }
  ended(): boolean {
    return this.final !== null;
  }
}

function joinParts(parts: string[]): string {
  return parts
    .map((t) => t.trim())
    .filter(Boolean)
    .join(' ');
}

type Sock = Pick<WebSocket, 'send' | 'close' | 'on' | 'readyState'>;
export type RelayOpts = {
  provider: LiveProvider;
  key: string;
  /** The languages the person speaks (Settings › Voice); one = fixed, none or several = detect. */
  languages: string[];
  removeFillers: boolean;
  /** The service's fixes for the final text (dictionary, filler words: finishText in dictate.ts). */
  finish: (text: string) => string;
  /** Opens the provider's socket (tests swap it). */
  connect?: (url: string, headers: Record<string, string>) => Sock;
  maxMs?: number;
  endWaitMs?: number;
};

/** Relays one page socket to the provider until the page ends it, the provider fails, or MAX_MS. */
export function relayLive(page: Sock, o: RelayOpts): void {
  const connect = o.connect ?? ((url: string, headers: Record<string, string>) => new WebSocket(url, { headers }));
  const tell = (m: Record<string, unknown>) => {
    if (page.readyState === WebSocket.OPEN) page.send(JSON.stringify(m));
  };
  const one = o.languages.length === 1 ? o.languages[0] : null;
  const url =
    o.provider === 'openai'
      ? OPENAI_URL()
      : `${XAI_URL()}?${new URLSearchParams({ model: XAI_MODEL(), sample_rate: String(LIVE_RATE.xai), encoding: 'pcm', interim_results: 'true', filler_words: String(!o.removeFillers), ...(one ? { language: one } : {}) })}`;
  let up: Sock;
  try {
    up = connect(url, { Authorization: `Bearer ${o.key}` });
  } catch (e) {
    tell({ type: 'error', message: String((e as Error).message || e) });
    return void page.close();
  }
  const oa = new OpenAiText();
  const xa = new XaiText();
  const full = () => (o.provider === 'openai' ? oa.full() : xa.full());
  let ready = false;
  let ending = false; // the page stopped (or MAX_MS): no more audio, the last words are on their way
  let over = false;
  const queue: Buffer[] = []; // audio that came before the provider was ready
  let uncommitted = 0; // OpenAI: bytes appended since the last commit (an empty commit is an error)
  let pendingCommits = 0; // OpenAI: commits sent and not yet answered
  let lastSent = '';
  let wait: ReturnType<typeof setTimeout> | undefined;
  let poll: ReturnType<typeof setInterval> | undefined;

  const sendUp = (m: Record<string, unknown>) => {
    if (up.readyState === WebSocket.OPEN) up.send(JSON.stringify(m));
  };
  const audio = (b: Buffer) => {
    if (o.provider === 'xai') return void (up.readyState === WebSocket.OPEN && up.send(b));
    uncommitted += b.length;
    sendUp({ type: 'input_audio_buffer.append', audio: b.toString('base64') });
  };
  const commit = () => {
    if (o.provider !== 'openai' || !uncommitted) return;
    uncommitted = 0;
    pendingCommits++;
    sendUp({ type: 'input_audio_buffer.commit' });
  };
  const changed = () => {
    const t = full();
    if (t !== lastSent) {
      lastSent = t;
      tell({ type: 'text', text: t });
    }
  };
  const end = (why?: string) => {
    if (over) return;
    over = true;
    clearTimeout(cap);
    clearTimeout(wait);
    clearInterval(poll);
    if (why) tell({ type: 'error', message: why });
    tell({ type: 'done', text: o.finish(full()) });
    try {
      up.close();
    } catch {}
    page.close();
  };
  // The last audio has gone: ask for the last words (OpenAI: the final commit, then every turn's final text; xAI:
  // audio.done, then transcript.done).
  const finishUp = () => {
    if (o.provider === 'xai') return sendUp({ type: 'audio.done' });
    commit();
    poll = setInterval(() => {
      if (pendingCommits === 0 && oa.settled()) end();
    }, 50);
  };
  const stop = () => {
    if (ending || over) return;
    ending = true;
    // Not answering in time: the text heard so far is the result.
    wait = setTimeout(() => end(), (o.endWaitMs ?? END_WAIT_MS) + (ready ? 0 : 3000));
    if (ready) finishUp();
  };
  const cap = setTimeout(() => stop(), o.maxMs ?? MAX_MS);

  up.on('open', () => {
    if (o.provider === 'openai')
      sendUp({
        type: 'session.update',
        session: {
          type: 'transcription',
          audio: {
            input: {
              format: { type: 'audio/pcm', rate: LIVE_RATE.openai },
              transcription: { model: OPENAI_MODEL(), delay: 'low', ...(o.languages.length ? { languages: o.languages } : {}) },
              turn_detection: null,
            },
          },
        },
      });
  });
  up.on('message', (data: WebSocket.RawData) => {
    let ev: Record<string, unknown>;
    try {
      ev = JSON.parse(String(data));
    } catch {
      return;
    }
    const type = String(ev.type ?? '');
    if (!ready && (type === 'session.updated' || type === 'transcript.created')) {
      ready = true;
      tell({ type: 'ready', rate: LIVE_RATE[o.provider] });
      for (const b of queue.splice(0)) audio(b);
      if (ending) finishUp();
      return;
    }
    if (type === 'error') {
      const err = (ev.error ?? ev) as { message?: unknown; code?: unknown };
      // An empty commit (silence after a pause) is no failure.
      if (err.code === 'input_audio_buffer_commit_empty') return void (pendingCommits = Math.max(0, pendingCommits - 1));
      return end(String(err.message ?? 'The speech service failed').slice(0, 200));
    }
    if (type === 'input_audio_buffer.committed') pendingCommits = Math.max(0, pendingCommits - 1);
    const moved = o.provider === 'openai' ? oa.take(ev) : xa.take(ev);
    if (moved) changed();
    if (o.provider === 'xai' && xa.ended()) end();
  });
  up.on('error', (e: Error) => end(`The speech service is not reachable: ${String(e.message || e).slice(0, 160)}`));
  up.on('close', () => {
    if (!over) end(ending ? undefined : 'The speech service closed the connection.');
  });

  page.on('message', (data: WebSocket.RawData, isBinary: boolean) => {
    if (over) return;
    if (isBinary) {
      if (ending) return;
      const b = Buffer.isBuffer(data) ? data : Buffer.from(data as ArrayBuffer);
      if (!ready) queue.push(b);
      else audio(b);
      return;
    }
    let m: { type?: string };
    try {
      m = JSON.parse(String(data));
    } catch {
      return;
    }
    if (m.type === 'commit' && ready && !ending) commit();
    else if (m.type === 'end') stop();
  });
  // The page went away: the provider's socket goes too, nothing is sent anywhere.
  page.on('close', () => {
    over = true;
    clearTimeout(cap);
    clearTimeout(wait);
    clearInterval(poll);
    try {
      up.close();
    } catch {}
  });
}
