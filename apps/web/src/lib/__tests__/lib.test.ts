import { describe, expect, it } from "vitest";

import { ApiError, fieldErrors, flattenDetails } from "@/lib/api/client";
import { filenameFromContentDisposition } from "@/lib/api/download";
import { parseSseChunk } from "@/lib/api/sse";
import { parseUnifiedDiff } from "@/lib/diff";
import { formatMs, formatPercent, formatPValue, formatScore, formatUsd, NA, parseApiDate } from "@/lib/format";

describe("format helpers never turn a missing value into 0", () => {
  it("renders n/a for null, undefined and NaN", () => {
    for (const f of [formatScore, formatPercent, formatMs, formatUsd, formatPValue]) {
      expect(f(null)).toBe(NA);
      expect(f(undefined)).toBe(NA);
      expect(f(Number.NaN)).toBe(NA);
    }
  });
  it("formats real zeros as zeros", () => {
    expect(formatScore(0)).toBe("0.000");
    expect(formatPercent(0)).toBe("0.0%");
    expect(formatUsd(0)).toBe("$0");
  });
  it("keeps small costs visible", () => {
    expect(formatUsd(0.000497)).toBe("$0.000497");
    expect(formatPValue(0.0002)).toBe("< 0.001");
  });
  it("treats API timestamps without an offset as UTC", () => {
    expect(parseApiDate("2026-12-02T16:45:07.999372")?.toISOString()).toBe("2026-12-02T16:45:07.999Z");
    expect(parseApiDate("2026-12-02T16:45:07+02:00")?.toISOString()).toBe("2026-12-02T14:45:07.000Z");
    expect(parseApiDate(null)).toBeNull();
  });
});

describe("API error details", () => {
  it("flattens strings, field objects and maps", () => {
    expect(flattenDetails(["a", { field: "name", message: "too short" }])).toEqual(["a", "name: too short"]);
    expect(flattenDetails({ field: "base_url" })).toEqual(["field: base_url"]);
    expect(flattenDetails(null)).toEqual([]);
  });
  it("maps server validation details to form fields", () => {
    const e = new ApiError(422, "validation_error", "request validation failed", [{ field: "temperature", message: "too high" }]);
    expect(fieldErrors(e)).toEqual({ temperature: "too high" });
    const single = new ApiError(422, "validation_error", "api_key_env 'FOO' is not allowlisted", { field: "api_key_env" });
    expect(fieldErrors(single)).toEqual({ api_key_env: "api_key_env 'FOO' is not allowlisted" });
  });
});

describe("download + SSE parsing", () => {
  it("reads filenames from Content-Disposition", () => {
    expect(filenameFromContentDisposition('attachment; filename="evalbench-run-1.json"')).toBe("evalbench-run-1.json");
    expect(filenameFromContentDisposition("attachment; filename*=UTF-8''r%C3%A9sum%C3%A9.csv")).toBe("résumé.csv");
    expect(filenameFromContentDisposition(null)).toBeNull();
  });
  it("parses event frames and ignores keep-alives", () => {
    expect(parseSseChunk('event: progress\ndata: {"percent": 50}')).toEqual({ event: "progress", data: '{"percent": 50}' });
    expect(parseSseChunk(": keep-alive")).toBeNull();
  });
});

describe("parseUnifiedDiff", () => {
  const diff = [
    "diff --git a/src/app.py b/src/app.py",
    "index 1111111..2222222 100644",
    "--- a/src/app.py",
    "+++ b/src/app.py",
    "@@ -1,4 +1,5 @@",
    " def add(a, b):",
    "-    return a - b",
    "+    # fixed operator",
    "+    return a + b",
    " ",
    " print(add(1, 2))",
    "diff --git a/README.md b/README.md",
    "new file mode 100644",
    "--- /dev/null",
    "+++ b/README.md",
    "@@ -0,0 +1,2 @@",
    "+# Title",
    "+--- not a file header",
    "",
  ].join("\n");

  it("splits files, counts changes and numbers lines", () => {
    const files = parseUnifiedDiff(diff);
    expect(files).toHaveLength(2);
    expect(files[0]).toMatchObject({ oldPath: "src/app.py", newPath: "src/app.py", additions: 2, deletions: 1 });
    const lines = files[0].hunks[0].lines;
    expect(lines.map((l) => l.kind)).toEqual(["context", "del", "add", "add", "context", "context"]);
    expect(lines[1]).toMatchObject({ oldNo: 2, newNo: null });
    expect(lines[3]).toMatchObject({ oldNo: null, newNo: 3 });
    expect(lines[5]).toMatchObject({ oldNo: 4, newNo: 5 });
  });
  it("does not mistake added lines starting with dashes for a file header", () => {
    const files = parseUnifiedDiff(diff);
    expect(files[1]).toMatchObject({ oldPath: null, newPath: "README.md", additions: 2, deletions: 0 });
    expect(files[1].hunks[0].lines[1].text).toBe("--- not a file header");
  });
  it("returns nothing for text that is not a diff", () => {
    expect(parseUnifiedDiff("hello world")).toEqual([]);
  });
});
