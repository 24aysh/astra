type Props = { className?: string; tone?: "light" | "dark" };

/** Three agents in formation: the Astra mark plus wordmark. */
export function Logo({ className = "", tone = "light" }: Props) {
  const text = tone === "light" ? "text-white" : "text-ink";
  return (
    <span className={`inline-flex items-center gap-2.5 ${className}`}>
      <svg viewBox="0 0 32 32" aria-hidden="true" className="h-7 w-7">
        <defs>
          <linearGradient id="astra-mark" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#9cc0ff" />
            <stop offset="1" stopColor="#1d5bff" />
          </linearGradient>
        </defs>
        <rect x="3" y="4" width="10" height="24" rx="5" fill="url(#astra-mark)" opacity="0.55" />
        <rect x="11" y="4" width="10" height="24" rx="5" fill="url(#astra-mark)" opacity="0.8" />
        <rect x="19" y="4" width="10" height="24" rx="5" fill="url(#astra-mark)" />
      </svg>
      <span className={`text-[1.375rem] font-semibold tracking-[-0.03em] ${text}`}>astra</span>
    </span>
  );
}
