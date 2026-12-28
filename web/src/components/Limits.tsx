import { useEffect } from "react";

/**
 * What the model gets wrong, as a first-class screen rather than a footnote.
 *
 * Every number here was measured on 2026-12-28 against 600,000 real tweets
 * held out of training (`python -m egpt.eval`). Nothing is rounded in the
 * model's favour, and the metrics where it loses are listed first.
 */
export function Limits({ onClose }: { onClose: () => void }) {
  useEffect(() => {
    const esc = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    document.addEventListener("keydown", esc);
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", esc);
      document.body.style.overflow = "";
    };
  }, [onClose]);

  return (
    <div className="fixed inset-0 z-50 flex flex-col justify-end">
      <button
        aria-label="Close"
        onClick={onClose}
        className="backdrop absolute inset-0 bg-black/60"
      />

      <div
        role="dialog"
        aria-modal="true"
        aria-label="What this model gets wrong"
        dir="ltr"
        className="sheet relative max-h-[88vh] overflow-y-auto rounded-t-[22px] bg-surface pb-[max(24px,env(safe-area-inset-bottom))]"
      >
        <div className="sticky top-0 z-10 bg-surface/85 px-5 pt-2.5 pb-3 backdrop-blur-xl">
          <div className="mx-auto mb-3 h-1 w-9 rounded-full bg-label-3/60" />
          <div className="flex items-baseline justify-between">
            <h2 className="text-[21px] font-semibold tracking-[-0.02em]">
              What it gets wrong
            </h2>
            <button
              onClick={onClose}
              className="tap text-[16px] text-amber"
            >
              Done
            </button>
          </div>
        </div>

        <div className="mx-auto max-w-[62ch] px-5">
          <p className="text-[15.5px] leading-[1.55] text-label-2">
            This model has 25.8 million parameters. The ones you are used to
            have hundreds of billions. It was trained for 33 minutes on a
            rented graphics card and cost $1.14. It is not finished, and these
            are the specific ways it fails.
          </p>

          <Section title="It loses the thread after about eight words">
            <p>
              It holds a phrase together and then drifts. The grammar stays
              plausible while the meaning falls apart, which is harder to spot
              than obvious nonsense.
            </p>
            <Quote
              ar="الديمقراطيه اقوي دوله عربيه في مصر"
              en="“democracy is the strongest Arab country in Egypt”"
            />
            <p>
              It reads 256 characters at a time. Anything that needs an argument
              to survive longer than that is beyond it.
            </p>
          </Section>

          <Section title="It is worst at exactly what it was built for">
            <p>
              The plan was posts about civic topics — democracy, freedom. Those
              are rare in a corpus of casual tweets, so they are where it
              degrades first. It is strongest on the everyday register it saw
              most: greetings, complaints, football, religious formulas.
            </p>
          </Section>

          <Section title="It repeats some of its training data word for word">
            <p>
              5.8% of the five-character sequences it produces appear verbatim
              in the training tweets, against 0% for held-out real ones. Some of
              that is unavoidable — <span dir="rtl" className="font-arabic">كل سنه وانتي طيبه</span>{" "}
              is a fixed phrase, not plagiarism — but the figure is a floor, not
              a ceiling: it was measured against 600,000 of 4.5 million tweets.
            </p>
          </Section>

          <Section title="It will say offensive things">
            <p>
              Trained on unfiltered social media, with no safety layer of any
              kind. It reproduces profanity and insults fluently, including when
              nothing in your prompt invited it.
            </p>
          </Section>

          <Section title="Nobody who speaks Egyptian has graded it yet">
            <p>
              The scoring tool exists and has never been run, because the
              hand-written reference set does not exist yet. Every claim on this
              page is a mechanical metric or one person reading samples — not
              the bar this project set for itself.
            </p>
          </Section>

          <h3 className="mt-7 mb-2.5 text-[13px] font-semibold text-label-2">
            Measured against 600,000 real tweets
          </h3>
          <dl className="tabular sq-md divide-y divide-hairline overflow-hidden bg-raised">
            <Metric
              k="Vocabulary range"
              model="0.465"
              real="0.617"
              verdict="worse"
            />
            <Metric
              k="Repeats itself"
              model="2.0%"
              real="0.3%"
              verdict="worse"
            />
            <Metric
              k="Copied word for word"
              model="5.8%"
              real="0%"
              verdict="worse"
            />
            <Metric
              k="Stops like a real post"
              model="99.7%"
              real="99.7%"
              verdict="match"
            />
            <Metric k="Emoji rate" model="1.62%" real="1.63%" verdict="match" />
            <Metric
              k="Written in Arabic"
              model="99.3%"
              real="98.3%"
              verdict="match"
            />
          </dl>

          <Section title="What would actually make it better">
            <p>
              Not more parameters. The loss was still falling when training
              stopped, so more steps on the same data is the cheapest gain
              available. After that: a reference set written by hand, so
              “better” stops being a matter of opinion.
            </p>
            <p>
              And the experiment this was all built for has not started. The
              question was how <em>little</em> Egyptian text is enough. This run
              used all of it.
            </p>
          </Section>

          <p className="mt-7 border-t border-hairline pt-4 text-[13.5px] leading-[1.5] text-label-3">
            Measured 28 December 2026 with{" "}
            <code className="text-label-2">python -m egpt.eval</code>. Working
            and broken runs are both written up in the repository.
          </p>
        </div>
      </div>
    </div>
  );
}

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="mt-7">
      <h3 className="text-[17px] font-semibold tracking-[-0.01em]">{title}</h3>
      <div className="mt-2 space-y-3 text-[15px] leading-[1.55] text-label-2">
        {children}
      </div>
    </section>
  );
}

function Quote({ ar, en }: { ar: string; en: string }) {
  return (
    <figure className="sq-md border-s-2 border-amber-dim bg-raised px-4 py-3">
      <p dir="rtl" className="font-arabic text-[19px] leading-[1.6] text-label">
        {ar}
      </p>
      <figcaption className="mt-1.5 text-[13.5px] text-label-3">{en}</figcaption>
    </figure>
  );
}

function Metric({
  k,
  model,
  real,
  verdict,
}: {
  k: string;
  model: string;
  real: string;
  verdict: "worse" | "match";
}) {
  return (
    <div className="flex items-center gap-3 px-4 py-2.5">
      <dt className="flex-1 text-[14.5px] text-label">{k}</dt>
      <dd
        className={`w-14 text-end text-[14.5px] ${
          verdict === "worse" ? "text-amber" : "text-label"
        }`}
      >
        {model}
      </dd>
      <dd className="w-14 text-end text-[14.5px] text-label-3">{real}</dd>
    </div>
  );
}
