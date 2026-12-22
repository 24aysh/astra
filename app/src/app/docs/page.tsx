import type { Metadata } from "next";
import { CodeBlock } from "@/components/code-block";
import { DocsNav } from "@/components/docs-nav";
import { InstallCommand } from "@/components/install-command";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import { loadDocs } from "@/lib/docs";

export const metadata: Metadata = {
  title: "Get started: Astra docs",
  description:
    "Install Astra, make your first request, and build agents, tools, streaming, memory and multi-agent workflows.",
};

export default async function DocsPage() {
  "use cache";
  const { sections, groups } = await loadDocs();

  return (
    <main className="min-h-screen">
      <section className="docs-wash relative text-white">
        <SiteHeader current="docs" />
        <div className="relative mx-auto max-w-[1320px] px-5 pt-16 pb-28 sm:px-8 sm:pt-20 lg:px-10 lg:pb-32">
          <h1 className="text-[clamp(2.25rem,5vw,3.75rem)] leading-[1.04] font-medium tracking-[-0.04em]">
            Get started with Astra
          </h1>
          <p className="mt-5 max-w-[58ch] text-[clamp(1rem,1.5vw,1.15rem)] leading-[1.6] text-white/80">
            Install the package, make one request, then add tools, memory and other agents as you
            need them.
          </p>
          <div className="mt-8">
            <InstallCommand />
          </div>
        </div>
      </section>

      <div className="on-light mx-auto grid max-w-[1320px] gap-10 px-5 pb-24 sm:px-8 lg:grid-cols-[232px_minmax(0,1fr)] lg:gap-16 lg:px-10">
        <aside className="lg:sticky lg:top-8 lg:max-h-[calc(100vh-4rem)] lg:self-start lg:overflow-y-auto lg:pb-8">
          <details className="group rounded-[14px] border border-[#e3e9f5] lg:hidden">
            <summary className="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-[15px] font-medium text-ink">
              Sections
              <svg viewBox="0 0 16 16" aria-hidden="true" className="h-4 w-4 text-slate transition-transform group-open:rotate-180">
                <path d="M3.5 6 8 10.5 12.5 6" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
              </svg>
            </summary>
            <div className="border-t border-[#e3e9f5] px-4 py-4">
              <DocsNav groups={groups} />
            </div>
          </details>
          <div className="hidden lg:block">
            <DocsNav groups={groups} />
          </div>
        </aside>

        <article className="min-w-0 max-w-[760px]">
          {sections.map((s, i) => {
            const startsGroup = i === 0 || sections[i - 1].group !== s.group;
            return (
              <section
                key={s.id}
                id={s.id}
                aria-labelledby={`${s.id}-title`}
                className={`scroll-mt-8 ${i === 0 ? "" : startsGroup ? "mt-20 border-t border-[#e3e9f5] pt-14" : "mt-14"}`}
              >
                {startsGroup && <p className="mb-2 text-[14px] font-medium text-astra">{s.group}</p>}
                <h2
                  id={`${s.id}-title`}
                  className="group/h text-[clamp(1.6rem,2.6vw,2rem)] leading-[1.15] font-medium tracking-[-0.03em] text-ink"
                >
                  <a href={`#${s.id}`} className="hover:text-astra">
                    {s.title}
                  </a>
                </h2>
                <div className="doc-prose mt-4">
                  {s.blocks.map((b, j) =>
                    b.kind === "code" ? (
                      <CodeBlock key={j} lang={b.lang} code={b.code} html={b.html} />
                    ) : (
                      <div key={j} dangerouslySetInnerHTML={{ __html: b.html }} />
                    ),
                  )}
                </div>
              </section>
            );
          })}
        </article>
      </div>

      <SiteFooter />
    </main>
  );
}
