import Link from "next/link";
import { Logo } from "@/components/logo";
import { REPO } from "@/components/site-header";

export function SiteFooter() {
  return (
    <footer className="on-light border-t border-[#e3e9f5]">
      <div className="mx-auto flex max-w-[1320px] flex-col gap-6 px-5 py-10 sm:flex-row sm:items-center sm:justify-between sm:px-8 lg:px-10">
        <div className="flex items-center gap-4">
          <Logo tone="dark" />
          <span className="text-[14px] text-slate">Typed agents for the OpenAI Responses API.</span>
        </div>
        <ul className="flex gap-6 text-[14px] text-slate">
          <li>
            <Link href="/docs" className="hover:text-ink">
              Docs
            </Link>
          </li>
          <li>
            <a href={`${REPO}/tree/main/examples`} className="hover:text-ink">
              Examples
            </a>
          </li>
          <li>
            <a href="https://pypi.org/project/astra-agents/" className="hover:text-ink">
              PyPI
            </a>
          </li>
          <li>
            <a href={REPO} className="hover:text-ink">
              GitHub
            </a>
          </li>
        </ul>
      </div>
    </footer>
  );
}
