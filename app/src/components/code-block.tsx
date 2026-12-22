import { CopyButton } from "@/components/copy-button";

const LABELS: Record<string, string> = { python: "Python", sh: "Terminal", text: "Output" };

export function CodeBlock({ lang, code, html }: { lang: string; code: string; html: string }) {
  const label = LABELS[lang] ?? lang;
  return (
    <figure className="my-6 overflow-hidden rounded-[14px] border border-[#e3e9f5] bg-[#f6f9ff]">
      <figcaption className="flex items-center justify-between border-b border-[#e3e9f5] py-1 pr-1.5 pl-4">
        <span className="font-mono text-[12px] text-slate">{label}</span>
        <CopyButton text={code} label={`${label} code`} />
      </figcaption>
      <div
        className="doc-code overflow-x-auto px-4 py-4 font-mono text-[13px] leading-[1.7]"
        dangerouslySetInnerHTML={{ __html: html }}
      />
    </figure>
  );
}
