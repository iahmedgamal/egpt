import { useEffect, useRef, useState } from "react";
import type { GenerateSettings, ModelInfo, Preset } from "../lib/api";
import { ModelPicker } from "./ModelPicker";

/**
 * The composer, shaped like an iOS message bar: a growing field with the send
 * control inside its trailing edge, pinned above the home indicator.
 *
 * Sampling controls are tucked behind a disclosure rather than shown by
 * default. The earlier version kept three sliders permanently on screen, which
 * put the model's knobs at the same visual weight as the thing you came to do.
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
  models,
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
  models: ModelInfo[];
  disabled?: boolean;
}) {
  const ref = useRef<HTMLTextAreaElement>(null);
  const [open, setOpen] = useState(false);

  // The top-k ceiling is the vocabulary: 192 is the whole alphabet for the
  // character model and a hard floor for BPE, where there are 8,192 to choose
  // from. A fixed 192 would silently cap the BPE model at 2% of its options.
  const vocab = models.find((m) => m.name === settings.model)?.vocab_size ?? 192;

  // Grow with the text, up to a ceiling, the way a message field does.
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 132)}px`;
  }, [value]);

  const send = () => {
    if (!streaming && !disabled) onSubmit();
  };

  return (
    <div className="sticky bottom-0 border-t border-hairline bg-ink/80 backdrop-blur-2xl">
      <div className="mx-auto max-w-2xl px-4 pt-2.5 pb-[max(10px,env(safe-area-inset-bottom))]">
        <ModelPicker
          models={models}
          selected={settings.model}
          onSelect={(model) => onSettings({ ...settings, model })}
          disabled={disabled || streaming}
        />

        {presets.length > 0 && !value && (
          <div className="rail -mx-4 mb-2.5 flex gap-2 overflow-x-auto px-4">
            {presets.map((p) => (
              <button
                key={p.label}
                onClick={() => {
                  onChange(p.prompt);
                  ref.current?.focus();
                }}
                disabled={disabled}
                dir="rtl"
                className="tap font-arabic shrink-0 rounded-full bg-surface px-3.5 py-1.5 text-[16px] text-label disabled:opacity-40"
              >
                {p.label}
              </button>
            ))}
          </div>
        )}

        <div className="sq-md flex items-end gap-2 bg-surface p-1.5 ps-3.5">
          <textarea
            ref={ref}
            dir="rtl"
            rows={1}
            value={value}
            disabled={disabled}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send();
              }
            }}
            placeholder="اكتب بالمصري…"
            className="font-arabic max-h-[132px] flex-1 resize-none bg-transparent py-1.5 text-[19px] leading-[1.5] text-label outline-none placeholder:text-label-3 disabled:opacity-50"
          />

          {streaming ? (
            <button
              onClick={onStop}
              aria-label="Stop generating"
              className="tap grid h-9 w-9 shrink-0 place-items-center rounded-full bg-raised"
            >
              <span className="h-3 w-3 rounded-[3px] bg-label" />
            </button>
          ) : (
            <button
              onClick={send}
              disabled={disabled || !value.trim()}
              aria-label="Write a post"
              className="tap grid h-9 w-9 shrink-0 place-items-center rounded-full bg-amber text-ink disabled:bg-raised disabled:text-label-3"
            >
              <svg viewBox="0 0 16 16" className="h-4 w-4" aria-hidden="true">
                <path
                  d="M8 13V3M3.5 7.5 8 3l4.5 4.5"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  fill="none"
                />
              </svg>
            </button>
          )}
        </div>

        <div dir="ltr" className="mt-1.5 flex items-center justify-between">
          <button
            onClick={() => setOpen((o) => !o)}
            aria-expanded={open}
            className="tap -ms-1 px-1 py-1 text-[13px] text-label-3"
          >
            {open ? "Hide controls" : "Controls"}
          </button>
          <span className="tabular text-[13px] text-label-3">
            {settings.max_tokens} characters max
          </span>
        </div>

        {open && (
          <div dir="ltr" className="sq-md mt-1 divide-y divide-hairline overflow-hidden bg-surface">
            <Slider
              label="Temperature"
              hint={
                settings.temperature < 0.6
                  ? "predictable"
                  : settings.temperature > 1
                    ? "wild"
                    : "balanced"
              }
              min={0.1}
              max={1.5}
              step={0.05}
              value={settings.temperature}
              format={(v) => v.toFixed(2)}
              onChange={(temperature) => onSettings({ ...settings, temperature })}
            />
            <Slider
              label="Top-k"
              hint={settings.top_k === 0 ? "every token" : "likeliest only"}
              min={0}
              max={vocab}
              step={1}
              value={settings.top_k}
              format={(v) => (v === 0 ? "off" : String(v))}
              onChange={(top_k) => onSettings({ ...settings, top_k })}
            />
            <Slider
              label="Length"
              hint="characters"
              min={20}
              max={400}
              step={10}
              value={settings.max_tokens}
              format={String}
              onChange={(max_tokens) => onSettings({ ...settings, max_tokens })}
            />
          </div>
        )}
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
    <label className="flex items-center gap-3 px-4 py-2.5">
      <span className="w-[86px] shrink-0 text-[14.5px] text-label">{label}</span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="h-1 flex-1 cursor-pointer appearance-none rounded-full bg-raised accent-amber"
      />
      <span className="tabular w-[62px] shrink-0 text-end text-[13px] text-label-2">
        {format(value)}
      </span>
      <span className="hidden w-[84px] shrink-0 text-[13px] text-label-3 sm:block">
        {hint}
      </span>
    </label>
  );
}
