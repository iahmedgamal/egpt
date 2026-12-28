import { useCallback, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Nav } from "./components/Nav";
import { Feed, type Turn } from "./components/Post";
import { Composer } from "./components/Composer";
import { Limits } from "./components/Limits";
import {
  fetchModels,
  fetchPresets,
  streamGeneration,
  type GenerateSettings,
} from "./lib/api";

export default function App() {
  const registry = useQuery({ queryKey: ["models"], queryFn: fetchModels });
  const presets = useQuery({ queryKey: ["presets"], queryFn: fetchPresets });

  const models = registry.data?.models ?? [];

  const [input, setInput] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [limits, setLimits] = useState(false);
  const [settings, setSettings] = useState<GenerateSettings>({
    temperature: 0.8,
    top_k: 40,
    max_tokens: 200,
    model: "",
  });

  // The server decides the default; the UI adopts it once, then the person
  // owns the choice. Picking a name here instead would hardcode a guess about
  // which checkpoints a deployment serves.
  const chosen = settings.model || registry.data?.default || "";
  const model = models.find((m) => m.name === chosen);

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
        { ...settings, model: chosen },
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
            "The model stopped responding. Check that the server is running.",
        }));
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  }, [input, settings, chosen]);

  const stop = useCallback(() => abortRef.current?.abort(), []);
  const unavailable = registry.isError;

  return (
    <div className="flex h-full flex-col">
      <Nav model={model} onExplain={() => setLimits(true)} />

      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-2xl px-4 pt-4">
          {unavailable ? (
            <ServerDown />
          ) : (
            <Feed
              turns={turns}
              streaming={streaming}
              model={model}
              onExplain={() => setLimits(true)}
            />
          )}
        </div>
      </main>

      <Composer
        value={input}
        onChange={setInput}
        onSubmit={generate}
        onStop={stop}
        streaming={streaming}
        settings={{ ...settings, model: chosen }}
        onSettings={setSettings}
        presets={presets.data ?? []}
        models={models}
        disabled={unavailable}
      />

      {limits && <Limits onClose={() => setLimits(false)} />}
    </div>
  );
}

/** Says what broke and what to do about it, in the interface's voice. */
function ServerDown() {
  return (
    <div dir="ltr" className="py-10">
      <h2 className="text-[19px] font-semibold">No model is loaded.</h2>
      <p className="mt-2.5 max-w-[58ch] text-[15px] leading-[1.55] text-label-2">
        The API is not reachable, or it started without a checkpoint. Train one
        and restart the server:
      </p>
      <pre className="sq-md mt-4 overflow-x-auto bg-surface p-4 text-[13px] leading-[1.6] text-label-2">
{`cd model
python -m egpt.train --config configs/smoke.json
cd ..
uvicorn server.app:app --port 8000`}
      </pre>
    </div>
  );
}
