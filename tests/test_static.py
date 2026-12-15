"""The page's scripts share one global scope (index.html loads them in order), so two
functions or constants with the same top-level name silently replace one another: the one
loaded last wins, and every caller of the other gets the wrong one."""

import re
from collections import Counter
from pathlib import Path

STATIC = Path(__file__).parents[1] / "src" / "schwazzle" / "static"
TOP = re.compile(r"^(?:async\s+)?function\s+(\w+)|^(?:const|let|var)\s+(\w+)\s*=", re.M)


def test_no_name_defined_twice() -> None:
    names: Counter[str] = Counter()
    sources = [p.read_text(encoding="utf-8") for p in sorted(STATIC.glob("*.js"))]
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    sources += re.findall(r"<script>(.*?)</script>", page, re.S)
    for src in sources:
        names.update(a or b for a, b in TOP.findall(src))
    assert not [n for n, k in names.items() if k > 1]
