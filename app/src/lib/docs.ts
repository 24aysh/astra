import { readFile } from "node:fs/promises";
import path from "node:path";
import { Marked, type Token, type Tokens } from "marked";
import { createHighlighter, type ThemeRegistration } from "shiki";

/** Same palette as the code card on the home page. */
const astraLight: ThemeRegistration = {
  name: "astra-light",
  type: "light",
  colors: { "editor.background": "#00000000", "editor.foreground": "#0a1633" },
  tokenColors: [
    { scope: ["comment", "punctuation.definition.comment"], settings: { foreground: "#8a94ab" } },
    { scope: ["keyword", "storage", "keyword.control", "keyword.operator.logical"], settings: { foreground: "#7c3aed" } },
    { scope: ["string", "punctuation.definition.string"], settings: { foreground: "#0f7b4f" } },
    {
      scope: [
        "entity.name.function",
        "support.function",
        "meta.function-call.generic",
        "entity.name.type",
        "entity.name.class",
        "support.type",
        "constant.numeric",
        "constant.language",
      ],
      settings: { foreground: "#1d5bff" },
    },
    { scope: ["variable.parameter.function.language.special"], settings: { foreground: "#4a5878" } },
  ],
};

export type Block =
  | { kind: "html"; html: string }
  | { kind: "code"; lang: string; code: string; html: string };

export type Section = { id: string; title: string; group: string; blocks: Block[] };
export type NavGroup = { title: string; items: { id: string; title: string }[] };

const slug = (s: string) =>
  s
    .toLowerCase()
    .replace(/[–—]/g, "-")
    .replace(/[^a-z0-9\s-]/g, "")
    .trim()
    .replace(/\s+/g, "-");

const LANG_ALIASES: Record<string, string> = { sh: "shellscript", bash: "shellscript", text: "text" };

/**
 * Reads content/docs.md. `#` headings name sidebar groups, `##` headings are sections.
 * Runs at build time only.
 */
export async function loadDocs(): Promise<{ sections: Section[]; groups: NavGroup[] }> {
  const source = await readFile(path.join(process.cwd(), "content/docs.md"), "utf8");
  const marked = new Marked({ gfm: true });
  const tokens = marked.lexer(source);

  const highlighter = await createHighlighter({
    themes: [astraLight],
    langs: ["python", "shellscript"],
  });

  const sections: Section[] = [];
  let group = "";
  let pending: Token[] = [];

  const flush = () => {
    const current = sections.at(-1);
    if (current && pending.length) {
      const list = Object.assign([...pending], { links: tokens.links });
      current.blocks.push({ kind: "html", html: marked.parser(list) });
    }
    pending = [];
  };

  for (const token of tokens) {
    if (token.type === "heading") {
      const heading = token as Tokens.Heading;
      flush();
      if (heading.depth === 1) {
        group = heading.text;
      } else {
        sections.push({ id: slug(heading.text), title: heading.text, group, blocks: [] });
      }
      continue;
    }
    if (token.type === "code") {
      const code = token as Tokens.Code;
      flush();
      const lang = LANG_ALIASES[code.lang ?? ""] ?? code.lang ?? "text";
      const html = highlighter.codeToHtml(code.text, {
        lang: lang === "text" ? "text" : lang,
        theme: "astra-light",
      });
      sections.at(-1)?.blocks.push({ kind: "code", lang: code.lang ?? "text", code: code.text, html });
      continue;
    }
    pending.push(token);
  }
  flush();

  const groups: NavGroup[] = [];
  for (const s of sections) {
    let g = groups.at(-1);
    if (!g || g.title !== s.group) {
      g = { title: s.group, items: [] };
      groups.push(g);
    }
    g.items.push({ id: s.id, title: s.title });
  }
  return { sections, groups };
}
