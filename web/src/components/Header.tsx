import type { ModelInfo } from "../lib/api";

/**
 * A thin rail of facts about the model, in Latin because they are measurements
 * rather than prose. The numbers are small on purpose -- this project's whole
 * claim is that the model is tiny, so hiding that would be dishonest.
 */
export function Header({ model }: { model?: ModelInfo }) {
  const millions = model ? (model.params / 1e6).toFixed(model.params < 1e6 ? 2 : 1) : null;

  return (
    <header dir="ltr" className="border-b border-gold/25 bg-nile-900/60">
      <div className="mx-auto flex max-w-3xl flex-wrap items-baseline gap-x-6 gap-y-1 px-5 py-3">
        <h1 className="text-[15px] font-semibold tracking-tight text-paper">
          EGPT
        </h1>
        <p className="font-arabic text-base text-lapis">مصري</p>

        {model ? (
          <dl className="tabular ms-auto flex flex-wrap items-baseline gap-x-5 gap-y-1 text-[12.5px] text-paper-dim">
            <Fact label="params" value={`${millions}M`} />
            <Fact label="vocab" value={`${model.vocab_size} chars`} />
            <Fact label="context" value={`${model.block_size} chars`} />
            <Fact label="bits/char" value={model.bpc.toFixed(3)} />
            <Fact label="device" value={model.device} />
          </dl>
        ) : (
          <p className="ms-auto text-[12.5px] text-paper-dim">connecting…</p>
        )}
      </div>
    </header>
  );
}

function Fact({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline gap-1.5">
      <dt className="text-lapis-dim">{label}</dt>
      <dd className="text-paper">{value}</dd>
    </div>
  );
}
