import { useCallback, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Header } from "./components/Header";
import { Transcript, type Turn } from "./components/Transcript";
import { Composer } from "./components/Composer";
import {
  fetchModel,
  fetchPresets,
  streamGeneration,
  type GenerateSettings,
} from "./lib/api";

export default function App() {
  const model = useQuery({ queryKey: ["model"], queryFn: fetchModel });
  const presets = useQuery({ queryKey: ["presets"], queryFn: fetchPresets });

  const [input, setInput] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [settings, setSettings] = useState<GenerateSettings>({
    temperature: 0.8,
    top_k: 40,
    max_tokens: 200,
  });

  const abortRef = useRef<AbortController | null>(null);
  const nextId = useRef(1);

  const generate = useCallback(async () => {
    const prompt = input.trim();
    const id = nextId.current++;

    setTurns((t) => [...t, { id, prompt, completion: "" }]);
    setInput("");
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    const update = (fn: (turn: Turn) => Turn) =>
      setTurns((t) => t.map((turn) => (turn.id === id ? fn(turn) : turn)));

    try {
      const done = await streamGeneration(
        prompt,
        settings,
        (c) => update((turn) => ({ ...turn, completion: turn.completion + c })),
        controller.signal,
      );
      update((turn) => ({ ...turn, done: done ?? undefined }));
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        update((turn) => ({
          ...turn,
          error:
            (err as Error).message ||
            "The model did not respond. Check that the server is running.",
        }));
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  }, [input, settings]);

  const stop = useCallback(() => abortRef.current?.abort(), []);

  const unavailable = model.isError;

  return (
    <div className="flex h-full flex-col">
      <Header model={model.data} />

      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-3xl px-5">
          {unavailable ? (
            <ServerDown />
          ) : (
            <Transcript turns={turns} streaming={streaming} model={model.data} />
          )}
        </div>
      </main>

      <Composer
        value={input}
        onChange={setInput}
        onSubmit={generate}
        onStop={stop}
        streaming={streaming}
        settings={settings}
        onSettings={setSettings}
        presets={presets.data ?? []}
        disabled={unavailable}
      />
    </div>
  );
}

/** Says what broke and how to fix it, in the interface's voice. */
function ServerDown() {
  return (
    <div dir="ltr" className="py-16">
      <h2 className="text-[19px] font-semibold text-paper">No model is loaded.</h2>
      <p className="mt-3 max-w-[62ch] text-[14.5px] leading-relaxed text-paper-dim">
        The API is not reachable, or it started without a checkpoint. Train one
        and restart the server:
      </p>
      <pre className="mt-5 overflow-x-auto rounded-md border border-line bg-nile-900 p-4 text-[13px] leading-relaxed text-lapis">
{`cd model
python -m egpt.train --config configs/smoke.json
cd ..
uvicorn server.app:app --port 8000`}
      </pre>
    </div>
  );
}
