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
 * The feed.
 *
 * Each generation renders as a post, because that is literally what the model
 * was trained to produce -- 4.5M tweets, nothing else. Showing the output in
 * the shape of its training data is honest rather than decorative: it is why
 * the model stops after ~60 characters and why it reaches for a greeting
 * unprompted.
 *
 * The author is the model itself. No avatar photo, no verification tick, no
 * invented human handle: the badge says "model", and the footer says the text
 * was generated. Nobody should be able to screenshot this and pass it off as
 * a person's post.
 */
export function Feed({
  turns,
  streaming,
  model,
  onExplain,
}: {
  turns: Turn[];
  streaming: boolean;
  model?: ModelInfo;
  onExplain: () => void;
}) {
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end", behavior: "smooth" });
  }, [turns.length, streaming]);

  if (turns.length === 0) return <Empty model={model} onExplain={onExplain} />;

  const lastId = turns[turns.length - 1].id;

  return (
    <div className="flex flex-col gap-3 pb-6">
      {turns.map((turn) => (
        <Post
          key={turn.id}
          turn={turn}
          live={streaming && turn.id === lastId}
        />
      ))}
      <div ref={endRef} />
    </div>
  );
}

function Post({ turn, live }: { turn: Turn; live: boolean }) {
  const empty = !turn.prompt && !turn.completion;

  return (
    <article className="post-in sq-lg bg-surface shadow-[0_1px_0_0_#ffffff0f_inset,0_8px_28px_-12px_#000000cc]">
      <div dir="ltr" className="flex items-center gap-2.5 px-4 pt-3.5">
        <Mark />
        <span className="text-[15px] font-semibold tracking-[-0.01em]">EGPT</span>
        <span className="sq-sm bg-raised px-1.5 py-px text-[11px] font-medium text-label-2">
          model
        </span>
        <span className="ms-auto text-[13px] text-label-3">
          {turn.done ? `${turn.done.seconds.toFixed(1)}s` : live ? "writing" : ""}
        </span>
      </div>

      <p
        dir="rtl"
        className="font-arabic px-4 pt-2.5 pb-3 text-[23px] leading-[1.7] sm:text-[26px]"
      >
        {turn.prompt && <span className="text-label-2">{turn.prompt}</span>}
        <span>{turn.completion}</span>
        {live && <span className="cursor" aria-hidden="true" />}
        {empty && !live && (
          <span className="text-[15px] text-label-3">(nothing — try again)</span>
        )}
      </p>

      {turn.error && (
        <p dir="ltr" className="border-t border-hairline px-4 py-2.5 text-[13px] text-red">
          {turn.error}
        </p>
      )}

      {turn.done && (
        <div dir="ltr" className="tabular flex items-center gap-4 border-t border-hairline px-4 py-2.5 text-[12.5px] text-label-3">
          <span>{turn.done.chars} characters</span>
          {turn.done.chars_per_second !== null && (
            <span>{turn.done.chars_per_second}/s</span>
          )}
          {!turn.done.finished && (
            <span className="ms-auto text-amber">
              hit the limit mid-sentence
            </span>
          )}
        </div>
      )}
    </article>
  );
}

/** A glyph, not a logo: the Arabic letter that starts مصري. */
function Mark() {
  return (
    <span
      aria-hidden="true"
      className="font-arabic grid h-7 w-7 place-items-center rounded-full bg-raised text-[15px] leading-none text-amber"
    >
      م
    </span>
  );
}

function Empty({
  model,
  onExplain,
}: {
  model?: ModelInfo;
  onExplain: () => void;
}) {
  return (
    <div className="pt-2 pb-6">
      <p
        dir="rtl"
        className="font-arabic text-[27px] leading-[1.65] sm:text-[31px]"
      >
        اكتب حاجة بالمصري، والموديل يكمّلها.
      </p>

      <p dir="ltr" className="mt-4 max-w-[58ch] text-[15px] leading-[1.55] text-label-2">
        {model && model.chars_per_token > 1
          ? `It writes a few characters at a time, in ${model.vocab_size.toLocaleString()} learned pieces of Egyptian`
          : "It writes one character at a time"}
        , the way it was trained — on 4.5 million Egyptian tweets and nothing
        else. It does not answer questions. Give it a few words and it keeps
        going.
      </p>

      <button
        onClick={onExplain}
        dir="ltr"
        className="tap sq-md mt-5 flex w-full items-center gap-2.5 bg-surface px-3.5 py-2.5 text-start"
      >
        <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-amber" />
        <span className="text-[14.5px] text-label">
          It gets things wrong. Here is exactly how
        </span>
        <Chevron />
      </button>

      {model && (
        <dl dir="ltr" className="tabular sq-md mt-5 divide-y divide-hairline overflow-hidden bg-surface">
          <Row k="Parameters" v={compact(model.params)} />
          <Row
            k="Vocabulary"
            v={
              model.chars_per_token > 1
                ? `${model.vocab_size.toLocaleString()} tokens`
                : `${model.vocab_size} characters`
            }
          />
          <Row
            k="Context"
            v={
              model.chars_per_token > 1
                ? `${model.block_size} tokens ≈ ${model.context_characters} characters`
                : `${model.block_size} characters`
            }
          />
          <Row k="Bits per character" v={model.bpc.toFixed(3)} />
        </dl>
      )}
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex items-center justify-between px-4 py-2.5">
      <dt className="text-[14.5px] text-label">{k}</dt>
      <dd className="text-[14.5px] text-label-2">{v}</dd>
    </div>
  );
}

function Chevron() {
  return (
    <svg
      viewBox="0 0 8 13"
      className="ms-auto h-3 w-3 shrink-0 text-label-3"
      fill="none"
      aria-hidden="true"
    >
      <path
        d="M1.5 1.5 6.5 6.5 1.5 11.5"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function compact(n: number) {
  return n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n.toLocaleString();
}
