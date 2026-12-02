/** Unified-diff parsing (pure, no React) used by CodeDiffViewer. */

export interface DiffLine {
  kind: "context" | "add" | "del" | "meta";
  text: string;
  oldNo: number | null;
  newNo: number | null;
}
export interface DiffHunk {
  header: string;
  lines: DiffLine[];
}
export interface DiffFile {
  oldPath: string | null;
  newPath: string | null;
  hunks: DiffHunk[];
  additions: number;
  deletions: number;
  isBinary: boolean;
}

/** Parse a unified diff (git or plain `diff -u`) into files → hunks → numbered lines. */
export function parseUnifiedDiff(diff: string): DiffFile[] {
  const files: DiffFile[] = [];
  let file: DiffFile | null = null;
  let hunk: DiffHunk | null = null;
  let oldNo = 0;
  let newNo = 0;
  // lines still expected by the current hunk header; when both reach 0 the hunk is complete
  let oldLeft = 0;
  let newLeft = 0;
  const clean = (p: string) => {
    const s = p.trim().split("\t")[0];
    if (s === "/dev/null") return null;
    return s.replace(/^[ab]\//, "");
  };
  const start = (): DiffFile => {
    const f: DiffFile = { oldPath: null, newPath: null, hunks: [], additions: 0, deletions: 0, isBinary: false };
    files.push(f);
    hunk = null;
    oldLeft = 0;
    newLeft = 0;
    return f;
  };
  const lines = diff.replace(/\r\n/g, "\n").split("\n");
  for (let i = 0; i < lines.length; i += 1) {
    const raw = lines[i];
    const inHunk = hunk !== null && (oldLeft > 0 || newLeft > 0);
    if (!inHunk) {
      if (raw.startsWith("diff --git ")) {
        file = start();
        const m = /^diff --git a\/(.+?) b\/(.+)$/.exec(raw);
        if (m) {
          file.oldPath = m[1];
          file.newPath = m[2];
        }
        continue;
      }
      if (raw.startsWith("--- ") && (lines[i + 1] ?? "").startsWith("+++ ")) {
        if (!file || file.hunks.length > 0) file = start();
        file.oldPath = clean(raw.slice(4));
        file.newPath = clean(lines[i + 1].slice(4));
        i += 1;
        continue;
      }
      if (raw.startsWith("Binary files ") || raw.startsWith("GIT binary patch")) {
        if (!file) file = start();
        file.isBinary = true;
        continue;
      }
      const h = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/.exec(raw);
      if (h) {
        if (!file) file = start();
        oldNo = Number(h[1]);
        newNo = Number(h[3]);
        oldLeft = h[2] === undefined ? 1 : Number(h[2]);
        newLeft = h[4] === undefined ? 1 : Number(h[4]);
        hunk = { header: raw, lines: [] };
        file.hunks.push(hunk);
        continue;
      }
      if (raw.startsWith("\\") && hunk) hunk.lines.push({ kind: "meta", text: raw, oldNo: null, newNo: null });
      continue; // preamble (index, mode lines…) or trailing text
    }
    if (!hunk || !file) continue;
    if (raw.startsWith("+")) {
      hunk.lines.push({ kind: "add", text: raw.slice(1), oldNo: null, newNo: newNo++ });
      file.additions += 1;
      newLeft -= 1;
    } else if (raw.startsWith("-")) {
      hunk.lines.push({ kind: "del", text: raw.slice(1), oldNo: oldNo++, newNo: null });
      file.deletions += 1;
      oldLeft -= 1;
    } else if (raw.startsWith("\\")) {
      hunk.lines.push({ kind: "meta", text: raw, oldNo: null, newNo: null });
    } else {
      // context line (a completely empty line is a context line whose leading space was stripped)
      hunk.lines.push({ kind: "context", text: raw.slice(1), oldNo: oldNo++, newNo: newNo++ });
      oldLeft -= 1;
      newLeft -= 1;
    }
  }
  return files.filter((f) => f.hunks.length > 0 || f.isBinary || f.oldPath || f.newPath);
}
