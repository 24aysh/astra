import { CopyButton } from "@/components/copy-button";

export const INSTALL = "pip install astra-agents";

/** The pip command on a translucent pill, for use on the blue wash. */
export function InstallCommand() {
  return (
    <div className="inline-flex h-12 items-center gap-1 rounded-full border border-white/20 bg-white/[0.07] pr-2 pl-5 backdrop-blur-sm">
      <code className="font-mono text-[13.5px] whitespace-nowrap text-white/90">
        <span className="mr-2 text-sky select-none">$</span>
        {INSTALL}
      </code>
      <CopyButton text={INSTALL} label="install command" tone="dark" />
    </div>
  );
}
