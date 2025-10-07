from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class SearchResult:
    filepath: str
    line_no: int
    line: str


class Agent:
    def __init__(self, root_path: str) -> None:
        self.root = Path(root_path).resolve()

    def _iter_text_files(self) -> List[Path]:
        exts = {".py", ".md", ".yml", ".yaml", ".txt", ".json"}
        files: List[Path] = []
        for p in self.root.rglob("*"):
            if p.is_file() and p.suffix.lower() in exts:
                files.append(p)
        return files

    def search(self, query: str, use_regex: bool = False) -> List[SearchResult]:
        import re

        results: List[SearchResult] = []
        patt = re.compile(query) if use_regex else None
        for f in self._iter_text_files():
            try:
                text = f.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for i, line in enumerate(text.splitlines(), start=1):
                if use_regex:
                    if patt and patt.search(line):
                        results.append(SearchResult(str(f), i, line))
                else:
                    if query in line:
                        results.append(SearchResult(str(f), i, line))
        return results

    def propose_edit(self, filepath: str, find: str, replace: str) -> str:
        p = (self.root / filepath).resolve()
        text = p.read_text(encoding="utf-8")
        preview = text.replace(find, replace)
        return self._unified_diff(str(p), text, preview)

    def apply_edit(self, filepath: str, find: str, replace: str) -> None:
        p = (self.root / filepath).resolve()
        text = p.read_text(encoding="utf-8")
        new_text = text.replace(find, replace)
        p.write_text(new_text, encoding="utf-8")

    def _unified_diff(self, filename: str, a: str, b: str) -> str:
        import difflib

        a_lines = a.splitlines(keepends=True)
        b_lines = b.splitlines(keepends=True)
        diff = difflib.unified_diff(a_lines, b_lines, fromfile=filename+" (orig)", tofile=filename+" (edit)")
        return "".join(diff)


