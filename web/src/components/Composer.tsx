import { useRef, type FormEvent, type KeyboardEvent } from "react";
import type { GenerateSettings, Preset } from "../lib/api";

/**
 * Input plus sampling controls.
 *
 * The controls are on the surface rather than behind a settings menu: this is a
 * research toy, and temperature is the most interesting thing you can change
 * about a language model. Hiding it would be hiding the point.
 */
export function Composer({
  value,
  onChange,
  onSubmit,
  onStop,
  streaming,
  settings,
  onSettings,
  presets,
  disabled,
}: {
  value: string;
  onChange: (v: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  streaming: boolean;
  settings: GenerateSettings;
  onSettings: (s: GenerateSettings) => void;
  presets: Preset[];
  disabled: boolean;
}) {
  const inputRef = useRef<HTMLTextAreaElement>(null);

  function submit(e: FormEvent) {
    e.preventDefault();
    if (!streaming && !disabled) onSubmit();
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!streaming && !disabled) onSubmit();
    }
  }

  return (
    <div className="border-t border-line bg-nile-900/70 backdrop-blur">
      <div className="mx-auto max-w-3xl px-5 py-4">
        {presets.length > 0 && !streaming && (
          <div dir="rtl" className="mb-3 flex flex-wrap gap-2">
            {presets.map((p) => (
              <button
                key={p.prompt}
                type="button"
                onClick={() => {
                  onChange(p.prompt);
                  inputRef.current?.focus();
                }}
                className="font-arabic rounded-full border border-line px-3 py-1 text-[17px] text-lapis transition-colors hover:border-lapis-dim hover:text-paper"
              >
                {p.label}
              </button>
            ))}
          </div>
        )}

        <form onSubmit={submit} className="flex items-end gap-3">
          <textarea
            ref={inputRef}
            dir="rtl"
            rows={1}
            value={value}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder="اكتب بالمصري…"
            disabled={disabled}
            className="font-arabic max-h-40 min-h-[3rem] flex-1 resize-none rounded-md border border-line bg-nile-700 px-4 py-2.5 text-[22px] leading-relaxed text-paper placeholder:text-lapis-dim focus:border-lapis-dim focus:outline-none disabled:opacity-50"
          />

          {streaming ? (
            <button
              type="button"
              onClick={onStop}
              className="shrink-0 rounded-md border border-gold/60 px-4 py-3 text-[13.5px] font-medium text-gold transition-colors hover:bg-gold/10"
            >
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={disabled}
              className="shrink-0 rounded-md bg-lapis px-5 py-3 text-[13.5px] font-semibold text-nile-900 transition-colors hover:bg-paper disabled:cursor-not-allowed disabled:opacity-40"
            >
              Continue
            </button>
          )}
        </form>

        <div dir="ltr" className="mt-4 flex flex-wrap items-center gap-x-7 gap-y-3">
          <Slider
            label="temperature"
            hint={
              settings.temperature < 0.6
                ? "repetitive"
                : settings.temperature > 1.1
                  ? "chaotic"
                  : "balanced"
            }
            min={0.1}
            max={1.6}
            step={0.05}
            value={settings.temperature}
            format={(v) => v.toFixed(2)}
            onChange={(temperature) => onSettings({ ...settings, temperature })}
          />
          <Slider
            label="top-k"
            hint={settings.top_k === 0 ? "all 192 characters" : "most likely only"}
            min={0}
            max={192}
            step={1}
            value={settings.top_k}
            format={(v) => (v === 0 ? "off" : String(v))}
            onChange={(top_k) => onSettings({ ...settings, top_k })}
          />
          <Slider
            label="length"
            hint="characters"
            min={40}
            max={600}
            step={20}
            value={settings.max_tokens}
            format={String}
            onChange={(max_tokens) => onSettings({ ...settings, max_tokens })}
          />
        </div>
      </div>
    </div>
  );
}

function Slider({
  label,
  hint,
  min,
  max,
  step,
  value,
  format,
  onChange,
}: {
  label: string;
  hint: string;
  min: number;
  max: number;
  step: number;
  value: number;
  format: (v: number) => string;
  onChange: (v: number) => void;
}) {
  return (
    <label className="flex items-center gap-2.5 text-[12.5px]">
      <span className="text-lapis-dim">{label}</span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-24"
        aria-label={label}
      />
      <span className="tabular w-10 text-paper">{format(value)}</span>
      <span className="text-lapis-dim/70">{hint}</span>
    </label>
  );
}
