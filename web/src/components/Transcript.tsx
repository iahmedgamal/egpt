import { useEffect, useRef } from "react";
import type { DoneInfo, ModelInfo } from "../lib/api";

export type Turn = {
  id: number;
  prompt: string;
  completion: string;
  done?: DoneInfo;
  error?: string;
};

/**
 * The conversation, such as it is.
 *
 * Deliberately not chat bubbles. EGPT does not answer questions -- it continues
 * text. So a turn is rendered as one continuous line: what you typed, then what
 * the model added, distinguished by weight and colour rather than split into
 * two boxes. Bubbles would imply a dialogue that is not happening.
 */
export function Transcript({
  turns,
  streaming,
  model,
}: {
  turns: Turn[];
  streaming: boolean;
  model?: ModelInfo;
}) {
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [turns, streaming]);

  if (turns.length === 0) return <Empty model={model} />;

  return (
    <div className="flex flex-col gap-10 py-10">
      {turns.map((turn) => (
        <article key={turn.id} dir="rtl">
          <p className="font-arabic text-[26px] leading-[1.85] sm:text-[30px]">
            {turn.prompt && <span className="text-lapis">{turn.prompt}</span>}
            <span className="text-paper">{turn.completion}</span>
            {streaming && turn.id === turns[turns.length - 1].id && (
              <span className="cursor" aria-hidden="true" />
            )}
          </p>

          {turn.error && (
            <p dir="ltr" className="mt-3 text-[13px] text-gold">
              {turn.error}
            </p>
          )}

          {turn.done && (
            <p dir="ltr" className="tabular mt-3 text-[12px] text-lapis-dim">
              {turn.done.chars} characters in {turn.done.seconds.toFixed(1)}s
              {turn.done.chars_per_second !== null &&
                ` · ${turn.done.chars_per_second}/s`}
              {!turn.done.finished && " · cut off at the limit, the model did not stop on its own"}
            </p>
          )}
        </article>
      ))}
      <div ref={endRef} />
    </div>
  );
}

/**
 * An empty screen is an invitation to act, and also the one place with room to
 * say what this thing actually is before someone types into it and is
 * disappointed.
 */
function Empty({ model }: { model?: ModelInfo }) {
  return (
    <div className="py-16">
      <p dir="rtl" className="font-arabic text-[30px] leading-[1.8] text-lapis sm:text-[34px]">
        اكتب حاجة بالمصري، والموديل يكمّلها.
      </p>
      <div dir="ltr" className="mt-8 max-w-[62ch] space-y-4 text-[14.5px] leading-relaxed text-paper-dim">
        <p>
          Write something in Egyptian Arabic and the model continues it, one
          character at a time. It is not an assistant and it does not answer
          questions — it was trained to continue tweets, so that is what it does.
        </p>
        <p>
          {model
            ? `This checkpoint has ${model.params.toLocaleString()} parameters and reads ${model.block_size} characters of context. `
            : ""}
          For comparison, the models you are used to have tens of billions. Expect
          real Egyptian words, correct register, and grammar that holds for a few
          words before it wanders. That gap is the research question.
        </p>
      </div>
    </div>
  );
}
