import { afterEach, describe, expect, it, vi } from 'vitest';
import { encodeWav, prepareRecording } from './wav';

afterEach(() => vi.unstubAllGlobals());

describe('encodeWav', () => {
  it('writes a mono 16-bit PCM header and clamps samples', async () => {
    const view = new DataView(
      await encodeWav(new Float32Array([0, 2, -2]), 16_000).arrayBuffer(),
    );
    const text = (at: number) =>
      String.fromCharCode(...[0, 1, 2, 3].map((i) => view.getUint8(at + i)));
    expect([text(0), text(8), text(36)]).toEqual(['RIFF', 'WAVE', 'data']);
    expect(view.getUint16(22, true)).toBe(1);
    expect(view.getUint32(24, true)).toBe(16_000);
    expect(view.getUint32(40, true)).toBe(6);
    expect([44, 46, 48].map((at) => view.getInt16(at, true))).toEqual([0, 32767, -32768]);
  });
});

describe('prepareRecording', () => {
  it('leaves WebM recordings untouched', async () => {
    const blob = new Blob(['x'], { type: 'audio/webm;codecs=opus' });
    expect(await prepareRecording(blob)).toEqual({ blob, filename: 'recording.webm' });
  });

  it('sends an undecodable iPhone recording under its real extension', async () => {
    vi.stubGlobal('AudioContext', class {
      decodeAudioData() { return Promise.reject(new Error('unsupported')); }
      close() { return Promise.resolve(); }
    });
    const blob = new Blob(['x'], { type: 'audio/mp4' });
    expect(await prepareRecording(blob)).toEqual({ blob, filename: 'recording.m4a' });
  });
});
