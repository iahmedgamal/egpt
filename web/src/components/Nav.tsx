import type { ModelInfo } from "../lib/api";

/**
 * iOS navigation: a translucent bar that blurs what scrolls under it, with the
 * large title below. The title is the dialect's own name, set in Arabic at a
 * size nothing else on the page competes with -- the page is about this
 * language, so the language is the largest thing on it.
 */
export function Nav({
  model,
  onExplain,
}: {
  model?: ModelInfo;
  onExplain: () => void;
}) {
  return (
    <header className="sticky top-0 z-30 bg-ink/75 backdrop-blur-2xl">
      <div className="mx-auto flex max-w-2xl items-center justify-between px-4 pt-[max(10px,env(safe-area-inset-top))] pb-2">
        <span className="text-[16px] font-semibold tracking-[-0.01em]">EGPT</span>
        <button
          onClick={onExplain}
          className="tap -me-1 rounded-full px-2 py-1 text-[14.5px] text-amber"
        >
          Limits
        </button>
      </div>

      <div className="mx-auto max-w-2xl px-4 pb-3">
        <h1
          dir="rtl"
          className="font-arabic text-[40px] leading-none font-semibold tracking-[-0.01em]"
        >
          مصري
        </h1>
        <p dir="ltr" className="tabular mt-2 text-end text-[13.5px] text-label-2">
          {model
            ? `${(model.params / 1e6).toFixed(1)}M parameters, trained from scratch on Egyptian tweets`
            : "Connecting to the model…"}
        </p>
      </div>
      <div className="h-px bg-hairline" />
    </header>
  );
}
