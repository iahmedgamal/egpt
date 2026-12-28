export type ModelInfo = {
  /** Registry key, e.g. "char" or "bpe". Sent back with every generate call. */
  name: string;
  label: string;
  blurb: string;
  params: number;
  params_non_embedding: number;
  vocab_size: number;
  block_size: number;
  n_layer: number;
  n_head: number;
  n_embd: number;
  step: number;
  val_loss: number;
  bpc: number;
  /** Characters one token carries. 1.0 for the character model, ~3.16 for BPE. */
  chars_per_token: number;
  /** block_size x chars_per_token: how much Egyptian the context actually holds. */
  context_characters: number;
  device: string;
  checkpoint: string;
};

export type ModelList = { default: string; models: ModelInfo[] };

export type Preset = { label: string; prompt: string };

export type GenerateSettings = {
  temperature: number;
  top_k: number;
  max_tokens: number;
  /** Which model answers. The server 404s on an unknown name rather than
      falling back, so a comparison can never be made against the wrong one. */
  model: string;
};

export type DoneInfo = {
  chars: number;
  /** Tokens emitted. Equals chars for the character model; ~1/3 of it for BPE. */
  tokens: number;
  seconds: number;
  chars_per_second: number | null;
  /** False when the model hit the token cap instead of ending by itself. */
  finished: boolean;
  model: string;
};

export type SSEEvent = { event: string; data: string };

/**
 * Split a buffer of Server-Sent Events into complete events, returning the
 * trailing partial event so the caller can keep it for the next chunk.
 *
 * Separators are matched as /\r?\n/ because the wire format is CRLF. An
 * earlier version split on "\n\n" and silently parsed nothing at all: the
 * bytes are "\r\n\r\n", which contains no "\n\n" substring, so every event
 * accumulated in the buffer forever. Generation worked, the screen stayed
 * empty, and a curl test that grepped the raw text passed because it never ran
 * this code. Hence the tests in api.test.ts.
 */
export function parseSSE(buffer: string): { events: SSEEvent[]; rest: string } {
  const blocks = buffer.split(/\r?\n\r?\n/);
  const rest = blocks.pop() ?? "";
  const events: SSEEvent[] = [];

  for (const block of blocks) {
    let event = "message";
    let data = "";
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data += line.slice(5).trim();
    }
    if (data) events.push({ event, data });
  }
  return { events, rest };
}

async function getJSON<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path} returned ${res.status}`);
  return res.json() as Promise<T>;
}

export const fetchModel = () => getJSON<ModelInfo>("/api/model");
export const fetchModels = () => getJSON<ModelList>("/api/models");
export const fetchPresets = () => getJSON<Preset[]>("/api/presets");

/**
 * Stream a completion, one character at a time.
 *
 * Uses fetch + a manual SSE parse rather than EventSource, because EventSource
 * cannot issue a POST and the sampling settings belong in a body, not a query
 * string. The buffer is kept across reads because a network chunk can split an
 * event in half -- see parseSSE.
 */
export async function streamGeneration(
  prompt: string,
  settings: GenerateSettings,
  onChar: (c: string) => void,
  signal: AbortSignal,
): Promise<DoneInfo | null> {
  const res = await fetch("/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, ...settings }),
    signal,
  });

  if (!res.ok || !res.body) {
    const detail = await res.text().catch(() => "");
    throw new Error(detail || `generate returned ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let done: DoneInfo | null = null;

  for (;;) {
    const { done: streamDone, value } = await reader.read();
    if (streamDone) break;
    buffer += decoder.decode(value, { stream: true });

    const { events, rest } = parseSSE(buffer);
    buffer = rest;

    for (const { event, data } of events) {
      if (event === "char") onChar((JSON.parse(data) as { c: string }).c);
      else if (event === "done") done = JSON.parse(data) as DoneInfo;
    }
  }
  return done;
}
