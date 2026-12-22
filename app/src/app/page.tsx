import Link from "next/link";
import type { ReactNode } from "react";
import { Chevron } from "@/components/chevron";
import { InstallCommand } from "@/components/install-command";
import { SiteFooter } from "@/components/site-footer";
import { REPO, SiteHeader } from "@/components/site-header";
import { StreamDemo } from "@/components/stream-demo";

/* Small topology glyphs: each one draws how agents are wired in that pattern. */
const dot = (cx: number, cy: number, filled = true) => (
  <circle cx={cx} cy={cy} r="4" className={filled ? "fill-astra" : "fill-white stroke-astra"} strokeWidth="1.5" />
);
const line = "stroke-[#9cb6ee]";

const GLYPHS: Record<string, ReactNode> = {
  sequential: (
    <>
      <path d="M8 20H72" className={line} strokeWidth="1.5" />
      {dot(8, 20)}
      {dot(40, 20)}
      {dot(72, 20)}
    </>
  ),
  parallel: (
    <>
      <path d="M8 20 40 6M8 20h32M8 20l32 14M40 6l32 14M40 20h32M40 34l32-14" className={line} strokeWidth="1.5" fill="none" />
      {dot(8, 20, false)}
      {dot(40, 6)}
      {dot(40, 20)}
      {dot(40, 34)}
      {dot(72, 20, false)}
    </>
  ),
  hierarchical: (
    <>
      <path d="M40 6 12 34M40 6v28M40 6l28 28" className={line} strokeWidth="1.5" fill="none" />
      {dot(40, 6, false)}
      {dot(12, 34)}
      {dot(40, 34)}
      {dot(68, 34)}
    </>
  ),
  evaluator: (
    <>
      <path d="M20 20c0-10 40-10 40 0" className={line} strokeWidth="1.5" fill="none" />
      <path d="M60 20c0 10-40 10-40 0" className={line} strokeWidth="1.5" fill="none" strokeDasharray="3 3" />
      {dot(20, 20)}
      {dot(60, 20, false)}
    </>
  ),
  graph: (
    <>
      <path d="M8 20h18M26 20l20-12M26 20l20 12M46 8l18 12M46 32l18-12" className={line} strokeWidth="1.5" fill="none" />
      {dot(8, 20, false)}
      {dot(26, 20)}
      {dot(46, 8)}
      {dot(46, 32)}
      {dot(64, 20)}
    </>
  ),
};

const FEATURES = [
  {
    api: 'tool_errors="return"',
    title: "Tool errors reach the model",
    body: "A tool that raises returns its error as the call's result, so the model can read it and try another way.",
  },
  {
    api: "partial_result(error)",
    title: "Stopped runs keep their work",
    body: "Hit a limit, lose the connection or press Ctrl-C: the turn's tool calls and results stay in the conversation.",
  },
  {
    api: "agent.stream()",
    title: "Progress as it happens",
    body: "Stream text, every tool call and every tool result from agents with tools, memory and delegation.",
  },
  {
    api: "ContextPolicy()",
    title: "Context without extra calls",
    body: "Token budgets are estimated locally, so compaction works with any OpenAI-compatible provider.",
  },
];

const PATTERNS = [
  {
    key: "sequential",
    name: "Astra",
    title: "Sequential",
    body: "Tasks run in a fixed order. Each one sees the original request and every earlier output.",
  },
  {
    key: "parallel",
    name: "ParallelAstra",
    title: "Parallel",
    body: "Independent tasks run at once, up to max_concurrency. A merger agent combines them when all succeed.",
  },
  {
    key: "hierarchical",
    name: "HierarchicalAstra",
    title: "Hierarchical",
    body: "A manager picks a task and a worker from a named pool, reviews the answer and can ask for a bounded revision.",
  },
  {
    key: "evaluator",
    name: "EvaluatorOptimizer",
    title: "Evaluator–optimizer",
    body: "A writer drafts, a separate critic returns a JSON verdict, and rejections become specific revision requests.",
  },
  {
    key: "graph",
    name: "StateGraph",
    title: "State graph",
    body: "Plain Python functions over typed state. Edges fan out, routes pick a branch, joins wait for all of them.",
  },
];

export default function Home() {
  return (
    <main className="min-h-screen">
      <section className="hero-wash relative overflow-hidden text-white">
        {/* Column rails, like a page grid showing through */}
        <div aria-hidden="true" className="pointer-events-none absolute inset-0 mx-auto hidden max-w-[1320px] border-x border-white/[0.07] lg:block" />

        <SiteHeader />

        <div className="relative z-10 mx-auto max-w-[1320px] px-5 pt-24 pb-20 text-center sm:px-8 sm:pt-32 lg:pb-24">
          <a
            href={`${REPO}/blob/main/examples/streaming_live.py`}
            className="group inline-flex items-center rounded-full border border-white/15 bg-white/[0.06] py-1 pr-1 pl-4 text-[14px] text-white/80 backdrop-blur-sm transition-colors hover:border-white/30"
          >
            <span className="whitespace-nowrap">Streaming with tools</span>
            <span className="ml-3 inline-flex items-center gap-1 whitespace-nowrap rounded-full bg-white/10 px-3 py-1 font-medium text-white transition-colors group-hover:bg-white/15">
              See the example <Chevron />
            </span>
          </a>

          <h1 className="mx-auto mt-10 max-w-[22ch] text-[clamp(2.5rem,6.4vw,5.25rem)] leading-[1.02] font-medium tracking-[-0.045em] text-balance">
            Agents that stay in bounds.
            <span className="block text-sky">Workflows you can read.</span>
          </h1>

          <p className="mx-auto mt-7 max-w-[58ch] text-[clamp(1.05rem,1.6vw,1.2rem)] leading-[1.55] text-white/80">
            Astra is a typed Python SDK for the OpenAI Responses API. Give agents tools and memory,
            cap every run, and connect them into workflows you can follow line by line.
          </p>

          <div className="mt-10 flex flex-col items-center justify-center gap-3 sm:flex-row">
            <Link
              href="/docs"
              className="inline-flex h-12 items-center gap-1.5 rounded-full bg-white px-6 text-[15px] font-medium text-ink shadow-[0_8px_24px_-8px_rgba(2,8,23,0.6)] transition-transform hover:-translate-y-px"
            >
              Read the quickstart <Chevron />
            </Link>
            <InstallCommand />
          </div>

          <div className="mt-16 sm:mt-20">
            <StreamDemo />
          </div>
        </div>
      </section>

      <section aria-labelledby="features-title" className="on-light mx-auto max-w-[1320px] px-5 pt-24 sm:px-8 lg:px-10 lg:pt-32">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <h2
            id="features-title"
            className="max-w-[18ch] text-[clamp(2rem,4vw,3rem)] leading-[1.05] font-medium tracking-[-0.035em] text-ink"
          >
            Built for agents that work for a while.
          </h2>
          <Link
            href="/docs#limits-and-stopped-runs"
            className="inline-flex items-center gap-1 text-[15px] font-medium text-astra hover:underline"
          >
            How stopped runs work <Chevron />
          </Link>
        </div>
        <ul className="mt-12 grid gap-px overflow-hidden rounded-[20px] border border-[#e3e9f5] bg-[#e3e9f5] sm:grid-cols-2 lg:grid-cols-4">
          {FEATURES.map((f) => (
            <li key={f.title} className="flex flex-col bg-white p-6 sm:p-7">
              <code className="self-start rounded-full bg-mist px-2.5 py-0.5 font-mono text-[12.5px] text-astra">
                {f.api}
              </code>
              <h3 className="mt-5 text-[18px] font-medium tracking-[-0.01em] text-ink">{f.title}</h3>
              <p className="mt-2 text-[15px] leading-[1.6] text-slate">{f.body}</p>
            </li>
          ))}
        </ul>
      </section>

      <section id="patterns" className="on-light mx-auto max-w-[1320px] px-5 py-24 sm:px-8 lg:px-10 lg:py-32">
        <div className="grid gap-12 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:gap-20">
          <div className="lg:sticky lg:top-12 lg:self-start">
            <h2 className="max-w-[14ch] text-[clamp(2rem,4vw,3rem)] leading-[1.05] font-medium tracking-[-0.035em] text-ink">
              Five ways to put agents together.
            </h2>
            <p className="mt-5 max-w-[46ch] text-[17px] leading-[1.6] text-slate">
              Every pattern is a plain class with explicit limits on requests, tool calls and
              revisions. When a limit is hit you get an error and the partial result, never a silent
              retry.
            </p>
            <a
              href={`${REPO}/tree/main/examples`}
              className="mt-7 inline-flex items-center gap-1 text-[15px] font-medium text-astra hover:underline"
            >
              Browse the examples <Chevron />
            </a>
          </div>

          <ul className="divide-y divide-[#e3e9f5] border-y border-[#e3e9f5]">
            {PATTERNS.map((p) => (
              <li key={p.key} className="grid grid-cols-[80px_1fr] items-start gap-6 py-7 sm:grid-cols-[96px_1fr] sm:gap-8">
                <svg viewBox="0 0 80 40" aria-hidden="true" className="mt-1 w-full">
                  {GLYPHS[p.key]}
                </svg>
                <div>
                  <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                    <h3 className="text-[19px] font-medium tracking-[-0.01em] text-ink">{p.title}</h3>
                    <code className="font-mono text-[13px] text-astra">{p.name}</code>
                  </div>
                  <p className="mt-1.5 max-w-[60ch] text-[15.5px] leading-[1.6] text-slate">{p.body}</p>
                </div>
              </li>
            ))}
          </ul>
        </div>
      </section>

      <SiteFooter />
    </main>
  );
}
