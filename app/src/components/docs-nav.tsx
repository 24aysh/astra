"use client";

import { useEffect, useState } from "react";
import type { NavGroup } from "@/lib/docs";

/** Sidebar contents. Marks the section currently being read. */
export function DocsNav({ groups }: { groups: NavGroup[] }) {
  const [active, setActive] = useState<string | null>(null);

  useEffect(() => {
    const ids = groups.flatMap((g) => g.items.map((i) => i.id));
    const els = ids.map((id) => document.getElementById(id)).filter((e): e is HTMLElement => !!e);
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting);
        if (visible.length) {
          visible.sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
          setActive(visible[0].target.id);
        }
      },
      // A section counts as current while its heading is in the top third of the screen.
      { rootMargin: "0px 0px -66% 0px" },
    );
    els.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, [groups]);

  return (
    <nav aria-label="Documentation">
      {groups.map((g) => (
        <div key={g.title} className="mb-7 last:mb-0">
          <p className="mb-2 text-[13.5px] font-semibold text-ink">{g.title}</p>
          <ul className="border-l border-[#e3e9f5]">
            {g.items.map((item) => (
              <li key={item.id}>
                <a
                  href={`#${item.id}`}
                  aria-current={active === item.id ? "location" : undefined}
                  className="-ml-px block border-l border-transparent py-1.5 pl-4 text-[14.5px] text-slate transition-colors hover:border-[#9cb6ee] hover:text-ink aria-[current=location]:border-astra aria-[current=location]:font-medium aria-[current=location]:text-astra"
                >
                  {item.title}
                </a>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </nav>
  );
}
