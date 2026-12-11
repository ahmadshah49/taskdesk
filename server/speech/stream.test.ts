import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import WebSocket from 'ws';
import { OpenAiText, relayLive, XaiText } from './stream.ts';

/** A socket double: what was sent, and a way to make it receive. */
class Fake extends EventEmitter {
  readyState: number = WebSocket.OPEN;
  sent: (string | Buffer)[] = [];
  closed = false;
  send(d: string | Buffer) {
    this.sent.push(d);
  }
  close() {
    if (this.closed) return;
    this.closed = true;
    this.readyState = WebSocket.CLOSED;
    this.emit('close');
  }
  json(): Record<string, unknown>[] {
    return this.sent.filter((d): d is string => typeof d === 'string').map((d) => JSON.parse(d));
  }
  /** Makes this socket receive a JSON message (provider → service) or a page frame. */
  hear(m: Record<string, unknown> | Buffer) {
    if (Buffer.isBuffer(m)) this.emit('message', m, true);
    else this.emit('message', Buffer.from(JSON.stringify(m)), false);
  }
}
const tick = () => new Promise((r) => setTimeout(r, 5));

function setup(provider: 'openai' | 'xai', opts: { languages?: string[] } = {}) {
  const page = new Fake();
  const up = new Fake();
  let asked: { url: string; headers: Record<string, string> } | null = null;
  relayLive(page as never, {
    provider,
    key: 'sk-test-key',
    languages: opts.languages ?? [],
    removeFillers: true,
    finish: (t) => t.replace(/\bum\b ?/g, ''),
    connect: (url, headers) => {
      asked = { url, headers };
      return up as never;
    },
    endWaitMs: 300,
  });
  return { page, up, asked: () => asked! };
}

test('OpenAI: deltas show as they come, the final text replaces them, the key never reaches the page', async () => {
  const { page, up, asked } = setup('openai', { languages: ['en'] });
  assert.match(asked().url, /intent=transcription/);
  assert.equal(asked().headers.Authorization, 'Bearer sk-test-key');
  up.emit('open');
  const update = up.json()[0] as { type: string; session: { type: string; audio: { input: { format: unknown; transcription: { model: string; languages: string[] }; turn_detection: unknown } } } };
  assert.equal(update.type, 'session.update');
  assert.equal(update.session.type, 'transcription');
  assert.deepEqual(update.session.audio.input.format, { type: 'audio/pcm', rate: 24000 });
  assert.equal(update.session.audio.input.transcription.model, 'gpt-live-transcribe');
  assert.deepEqual(update.session.audio.input.transcription.languages, ['en']);
  assert.equal(update.session.audio.input.turn_detection, null);
  // Audio before the session is ready waits, then goes as base64.
  page.hear(Buffer.from([1, 2, 3, 4]));
  assert.equal(up.json().filter((m) => m.type === 'input_audio_buffer.append').length, 0);
  up.hear({ type: 'session.updated' });
  assert.deepEqual(page.json()[0], { type: 'ready', rate: 24000 });
  assert.deepEqual(up.json().find((m) => m.type === 'input_audio_buffer.append'), { type: 'input_audio_buffer.append', audio: Buffer.from([1, 2, 3, 4]).toString('base64') });
  // Live text while speaking.
  up.hear({ type: 'conversation.item.input_audio_transcription.delta', item_id: 'a', delta: 'um hello ' });
  up.hear({ type: 'conversation.item.input_audio_transcription.delta', item_id: 'a', delta: 'wor' });
  assert.equal(page.json().at(-1)!.text, 'um hello wor');
  // A pause: the page commits; the turn's final text replaces its deltas.
  page.hear({ type: 'commit' });
  assert.ok(up.json().some((m) => m.type === 'input_audio_buffer.commit'));
  up.hear({ type: 'input_audio_buffer.committed', item_id: 'a' });
  up.hear({ type: 'conversation.item.input_audio_transcription.completed', item_id: 'a', transcript: 'Um, hello world.' });
  assert.equal(page.json().at(-1)!.text, 'Um, hello world.');
  // A second turn, then the stop: the last commit, its final text, then done.
  page.hear(Buffer.from([5, 6]));
  up.hear({ type: 'conversation.item.input_audio_transcription.delta', item_id: 'b', delta: 'again' });
  assert.equal(page.json().at(-1)!.text, 'Um, hello world. again');
  page.hear({ type: 'end' });
  assert.equal(up.json().filter((m) => m.type === 'input_audio_buffer.commit').length, 2);
  up.hear({ type: 'input_audio_buffer.committed', item_id: 'b' });
  up.hear({ type: 'conversation.item.input_audio_transcription.completed', item_id: 'b', transcript: 'Again.' });
  await new Promise((r) => setTimeout(r, 80));
  assert.deepEqual(page.json().at(-1), { type: 'done', text: 'Um, hello world. Again.' });
  assert.ok(page.closed && up.closed);
  assert.ok(!page.sent.some((m) => String(m).includes('sk-test-key')), 'the key never goes to the page');
});

test('OpenAI: a provider that never answers the last turn still ends with the text heard', async () => {
  const { page, up } = setup('openai');
  up.emit('open');
  up.hear({ type: 'session.updated' });
  page.hear(Buffer.from([1, 2]));
  up.hear({ type: 'conversation.item.input_audio_transcription.delta', item_id: 'a', delta: 'half' });
  page.hear({ type: 'end' });
  await new Promise((r) => setTimeout(r, 400));
  assert.deepEqual(page.json().at(-1), { type: 'done', text: 'half' });
});

test('xAI: interim text changes, final chunks lock, audio.done ends with the whole text', async () => {
  const { page, up, asked } = setup('xai', { languages: ['de'] });
  const u = new URL(asked().url);
  assert.equal(u.origin + u.pathname, 'wss://api.x.ai/v1/stt');
  assert.equal(u.searchParams.get('sample_rate'), '16000');
  assert.equal(u.searchParams.get('encoding'), 'pcm');
  assert.equal(u.searchParams.get('interim_results'), 'true');
  assert.equal(u.searchParams.get('filler_words'), 'false');
  assert.equal(u.searchParams.get('language'), 'de');
  up.emit('open');
  page.hear(Buffer.from([9, 9]));
  up.hear({ type: 'transcript.created' });
  assert.deepEqual(page.json()[0], { type: 'ready', rate: 16000 });
  assert.ok(Buffer.isBuffer(up.sent[0]), 'audio goes as binary');
  up.hear({ type: 'transcript.partial', text: 'Hallo', is_final: false });
  up.hear({ type: 'transcript.partial', text: 'Hallo Welt', is_final: true });
  up.hear({ type: 'transcript.partial', text: 'wie', is_final: false });
  assert.equal(page.json().at(-1)!.text, 'Hallo Welt wie');
  page.hear({ type: 'commit' }); // no commits for xAI: its own end of turn
  page.hear({ type: 'end' });
  assert.deepEqual(up.json().at(-1), { type: 'audio.done' });
  up.hear({ type: 'transcript.done', text: 'Hallo Welt, wie geht es?' });
  await tick();
  assert.deepEqual(page.json().at(-1), { type: 'done', text: 'Hallo Welt, wie geht es?' });
});

test('a provider error ends it and says why', async () => {
  const { page, up } = setup('openai');
  up.emit('open');
  up.hear({ type: 'session.updated' });
  up.hear({ type: 'error', error: { message: 'Incorrect API key provided' } });
  await tick();
  const m = page.json();
  assert.deepEqual(m.at(-2), { type: 'error', message: 'Incorrect API key provided' });
  assert.equal(m.at(-1)!.type, 'done');
});

test('the page leaving closes the provider socket', () => {
  const { page, up } = setup('openai');
  up.emit('open');
  page.close();
  assert.ok(up.closed);
});

test('the text joins turns in the order they came', () => {
  const t = new OpenAiText();
  t.take({ type: 'conversation.item.input_audio_transcription.delta', item_id: '1', delta: 'one' });
  t.take({ type: 'conversation.item.input_audio_transcription.delta', item_id: '2', delta: 'two' });
  t.take({ type: 'conversation.item.input_audio_transcription.completed', item_id: '2', transcript: 'Two.' });
  assert.equal(t.full(), 'one Two.');
  assert.equal(t.settled(), false);
  const x = new XaiText();
  x.take({ type: 'transcript.partial', text: 'a', is_final: true });
  x.take({ type: 'transcript.partial', text: 'b', is_final: false });
  assert.equal(x.full(), 'a b');
});
