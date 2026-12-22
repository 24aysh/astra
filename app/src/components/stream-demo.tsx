"use client";

import { useCallback, useEffect, useRef, useState } from "react";

type Tok = [cls: string, text: string];

const K = "text-[#7c3aed]"; // keyword
const S = "text-[#0f7b4f]"; // string
const F = "text-[#1d5bff]"; // call / name
const P = "text-ink"; // plain

const CODE: Tok[][] = [
  [[K, "from "], [P, "astra "], [K, "import "], [P, "LLM, Agent, tool"]],
  [],
  [[F, "@tool"]],
  [[K, "def "], [F, "read_file"], [P, "(path: str) -> str:"]],
  [[S, '    """Read a text file."""']],
  [[K, "    return "], [F, "open"], [P, "(path).read()"]],
  [],
  [[P, "agent = "], [F, "Agent"], [P, "("]],
  [[P, "    llm="], [F, "LLM"], [P, "("], [S, '"gpt-6-luna"'], [P, "),"]],
  [[P, "    role="], [S, '"Code reviewer"'], [P, ", goal="], [S, '"Explain code"'], [P, ","]],
  [[P, "    tools=[read_file],"]],
  [[P, ")"]],
  [],
  [[K, "for "], [P, "event "], [K, "in "], [P, "agent."], [F, "stream"], [P, "("], [S, '"What does app.py do?"'], [P, "):"]],
  [[K, "    if "], [P, "event.type == "], [S, '"tool_call"'], [P, ":"]],
  [[F, "        print"], [P, "("], [S, '"running"'], [P, ", event.tool_call.name)"]],
  [[K, "    elif "], [P, "event.type == "], [S, '"text_delta"'], [P, ":"]],
  [[F, "        print"], [P, "(event.delta, end="], [S, '""'], [P, ")"]],
];

const OUTPUT =
  "app.py starts a small web server. It reads its settings from the environment, registers two routes, and serves them on port 8000.";

// Split into word-sized deltas, the way text arrives from the Responses API.
const DELTAS = OUTPUT.match(/\S+\s*/g) ?? [OUTPUT];

// Tool progress before any text: 0 = not started, 1 = running, 2 = finished.
type ToolPhase = 0 | 1 | 2;

export function StreamDemo() {
  const [shown, setShown] = useState(0);
  const [done, setDone] = useState(false);
  const [tool, setTool] = useState<ToolPhase>(0);
  const timer = useRef<number | null>(null);

  const stop = () => {
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = null;
  };

  const play = useCallback(() => {
    stop();
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    // All state changes happen in timer callbacks, never synchronously in the effect.
    if (reduce) {
      timer.current = window.setTimeout(() => {
        setTool(2);
        setShown(DELTAS.length);
        setDone(true);
      }, 0);
      return;
    }
    let i = 0;
    const reset = () => {
      setTool(0);
      setShown(0);
      setDone(false);
      timer.current = window.setTimeout(() => {
        setTool(1);
        timer.current = window.setTimeout(() => {
          setTool(2);
          timer.current = window.setTimeout(tick, 500);
        }, 900);
      }, 600);
    };
    const tick = () => {
      i += 1;
      setShown(i);
      if (i < DELTAS.length) {
        timer.current = window.setTimeout(tick, 45 + Math.random() * 70);
      } else {
        timer.current = window.setTimeout(() => setDone(true), 260);
      }
    };
    timer.current = window.setTimeout(reset, 0);
  }, []);

  useEffect(() => {
    play();
    return stop;
  }, [play]);

  return (
    <div className="relative mx-auto w-full max-w-[980px] overflow-hidden rounded-[20px] bg-white text-left shadow-[0_40px_80px_-30px_rgba(2,8,23,0.55),0_0_0_1px_rgba(255,255,255,0.6)]">
      <div className="grid grid-cols-1 md:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
        {/* Code */}
        <div className="min-w-0 border-b border-[#e6ecf7] md:border-r md:border-b-0">
          <div className="flex items-center justify-between px-5 pt-4 pb-2">
            <span className="font-mono text-[12px] text-slate">review.py</span>
            <span className="rounded-full bg-mist px-2.5 py-0.5 text-[12px] font-medium text-astra">
              Python 3.10+
            </span>
          </div>
          <pre className="overflow-x-auto px-5 pt-2 pb-6 font-mono text-[12.5px] leading-[1.75]">
            <code>
              {CODE.map((line, i) => (
                <div key={i} className="flex">
                  <span aria-hidden="true" className="mr-4 inline-block w-4 shrink-0 text-right text-[#c3cbdc] select-none">
                    {i + 1}
                  </span>
                  <span>
                    {line.length === 0
                      ? " "
                      : line.map(([cls, text], j) => (
                          <span key={j} className={cls}>
                            {text}
                          </span>
                        ))}
                  </span>
                </div>
              ))}
            </code>
          </pre>
        </div>

        {/* Output */}
        <div className="flex min-h-[260px] min-w-0 flex-col bg-[#f6f9ff]">
          <div className="flex items-center justify-between px-5 pt-4 pb-2">
            <span className="font-mono text-[12px] text-slate">Sample output</span>
            <button
              type="button"
              onClick={play}
              className="inline-flex items-center gap-1.5 rounded-full bg-astra px-3 py-1 text-[12.5px] font-medium text-white transition-colors hover:bg-[#1449d6]"
            >
              <svg viewBox="0 0 16 16" className="h-3 w-3" aria-hidden="true">
                <path d="M4 2.8v10.4L13 8z" fill="currentColor" />
              </svg>
              Run again
            </button>
          </div>
          <div className="px-5 pt-2 font-mono text-[12.5px] leading-[1.7]">
            {tool > 0 ? (
              <div className="flex items-center gap-2 text-slate">
                <span
                  aria-hidden="true"
                  className={
                    tool === 1
                      ? "h-1.5 w-1.5 rounded-full bg-astra motion-safe:animate-pulse"
                      : "h-1.5 w-1.5 rounded-full bg-[#0f7b4f]"
                  }
                />
                <span>
                  {tool === 1 ? "running" : "ran"} <span className="text-ink">read_file</span>(
                  <span className="text-[#0f7b4f]">&quot;app.py&quot;</span>)
                </span>
              </div>
            ) : (
              <div aria-hidden="true" className="h-[1.7em]" />
            )}
          </div>
          <p
            aria-live="polite"
            className="flex-1 px-5 pt-2 pb-4 text-[15px] leading-[1.6] text-ink"
          >
            {DELTAS.slice(0, shown).map((d, i) => (
              <span
                key={i}
                className={
                  !done && i === shown - 1
                    ? "rounded-sm bg-[#d7e4ff] transition-colors"
                    : "transition-colors duration-700"
                }
              >
                {d}
              </span>
            ))}
            {!done && <span className="caret ml-0.5 inline-block h-[1.05em] w-[2px] translate-y-[3px] bg-astra" />}
          </p>
          <div className="border-t border-[#e6ecf7] px-5 py-3 font-mono text-[12px] text-slate">
            {done ? (
              <span>
                <span className="text-[#0f7b4f]">completed</span> 1 tool call, {DELTAS.length}{" "}
                text_delta events
              </span>
            ) : tool < 2 ? (
              <span>
                <span className="text-astra">{tool === 1 ? "tool_call" : "waiting"}</span>{" "}
                {tool === 1 ? "read_file" : ""}
              </span>
            ) : (
              <span>
                <span className="text-astra">text_delta</span> {shown}/{DELTAS.length}
              </span>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
