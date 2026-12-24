/** Sample rate speech-to-text models expect; higher rates only add upload size. */
const TARGET_RATE = 16_000;

/** Encode mono samples as a 16-bit PCM WAV file. */
export function encodeWav(samples: Float32Array, sampleRate: number): Blob {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const ascii = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
  };
  ascii(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  ascii(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  ascii(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((sample, i) => {
    const s = Math.max(-1, Math.min(1, sample));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  });
  return new Blob([view.buffer as ArrayBuffer], { type: 'audio/wav' });
}

/**
 * Name a recording after its real container, converting Safari's to WAV.
 *
 * Safari on iPhone records MP4, which speech APIs often reject or mis-hear.
 * Decoding it here and uploading WAV avoids that. If decoding fails, the
 * original recording is sent under its true extension.
 */
export async function prepareRecording(
  blob: Blob,
): Promise<{ blob: Blob; filename: string }> {
  if (!blob.type.includes('mp4') && !blob.type.includes('aac')) {
    return { blob, filename: 'recording.webm' };
  }
  let context: AudioContext | undefined;
  try {
    context = new AudioContext();
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    const offline = new OfflineAudioContext(
      1,
      Math.max(1, Math.ceil(decoded.duration * TARGET_RATE)),
      TARGET_RATE,
    );
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start();
    const mono = await offline.startRendering();
    return {
      blob: encodeWav(mono.getChannelData(0), TARGET_RATE),
      filename: 'recording.wav',
    };
  } catch {
    return { blob, filename: 'recording.m4a' };
  } finally {
    void context?.close().catch(() => {});
  }
}
