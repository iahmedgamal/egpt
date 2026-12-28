import type { ModelInfo } from "../lib/api";

/**
 * Picks which model answers.
 *
 * Shaped as an iOS segmented control, and it carries the two numbers that make
 * the choice mean something rather than just naming the options: bits per
 * character, and how much Egyptian the context window actually holds. The
 * project exists to compare tokenizers, so the comparison belongs in front of
 * the person using it, not buried in a model card.
 */
export function ModelPicker({
  models,
  selected,
  onSelect,
  disabled,
}: {
  models: ModelInfo[];
  selected: string;
  onSelect: (name: string) => void;
  disabled?: boolean;
}) {
  // Nothing to choose between: say nothing.
  if (models.length < 2) return null;

  const current = models.find((m) => m.name === selected);

  return (
    <div dir="ltr" className="mb-2.5">
      <div
        role="radiogroup"
        aria-label="Model"
        className="sq-md flex gap-1 bg-surface p-1"
      >
        {models.map((m) => {
          const active = m.name === selected;
          return (
            <button
              key={m.name}
              role="radio"
              aria-checked={active}
              disabled={disabled}
              onClick={() => onSelect(m.name)}
              className={[
                "tap flex-1 rounded-[9px] px-3 py-1.5 text-[13px] transition-colors",
                active
                  ? "bg-raised font-medium text-label-1"
                  : "text-label-2 hover:text-label-1",
                "disabled:opacity-40",
              ].join(" ")}
            >
              {m.label}
              <span className="tabular ms-1.5 text-[11px] text-label-3">
                {m.bpc.toFixed(3)}
              </span>
            </button>
          );
        })}
      </div>

      {current && (
        <p className="tabular mt-1.5 px-1 text-[11px] leading-[1.45] text-label-3">
          {current.params.toLocaleString()} parameters ·{" "}
          {current.vocab_size.toLocaleString()} vocabulary ·{" "}
          {current.context_characters} characters of context
        </p>
      )}
    </div>
  );
}
