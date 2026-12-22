import Link from "next/link";
import { Logo } from "@/components/logo";
export const REPO = "https://github.com/24aysh/legion";
const X_PROFILE = "https://x.com/24aysh";

const NAV = [
  { label: "Docs", href: "/docs" },
  { label: "Patterns", href: "/#patterns" },
  { label: "Examples", href: `${REPO}/tree/main/examples` },
];

/** Top bar used on every page. It always sits on the dark top of the hero wash. */
export function SiteHeader({ current }: { current?: "docs" }) {
  return (
    <header className="relative z-10 border-b border-white/[0.08]">
      <nav className="mx-auto flex h-16 max-w-[1320px] items-center justify-between px-5 sm:px-8 lg:px-10">
        <Link href="/" aria-label="Astra home">
          <Logo />
        </Link>
        <ul className="hidden items-center gap-8 text-[15px] text-white/80 md:flex">
          {NAV.map((n) => (
            <li key={n.label}>
              <Link
                href={n.href}
                aria-current={current === "docs" && n.href === "/docs" ? "page" : undefined}
                className="transition-colors hover:text-white aria-[current=page]:text-white"
              >
                {n.label}
              </Link>
            </li>
          ))}
        </ul>
        <div className="flex items-center gap-5 text-[15px]">
          <a href={REPO} className="hidden text-white/80 transition-colors hover:text-white sm:inline">
            GitHub
          </a>
          <a
            href={X_PROFILE}
            target="_blank"
            rel="noopener noreferrer"
            aria-label="@24aysh on X"
            className="inline-flex items-center gap-2 font-medium text-white"
          >
            <svg viewBox="0 0 24 24" aria-hidden="true" className="h-[15px] w-[15px]">
              <path
                fill="currentColor"
                d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z"
              />
            </svg>
            @24aysh
          </a>
        </div>
      </nav>
    </header>
  );
}
