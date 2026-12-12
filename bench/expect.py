"""What it makes sense to expect of the randomised bench (trials.py), as named checks with a
pass mark each. A check that fails says either that Schwazzle measures something other than
the accent (the microphone, the room, the software), or that the mark was wrong.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from bench import report
from schwazzle import habits
from schwazzle.accent import Accent
from schwazzle.habits import Observation

# Codes the app refuses a bad recording with (api.py): not a fault when the setup is bad.
QUALITY = {"TOO-NOISY", "CLIPPED", "NO-SPEECH", "TOO-LITTLE-SPEECH", "NO-MATCH"}
NATIVE = ("native", "synthetic")
BAD_SHIFT = 10.0  # points a bad setup may move a score it doesn't refuse


@dataclass(frozen=True)
class Check:
    name: str
    about: str  # what is measured, in plain words
    value: float
    mark: float
    higher: bool  # the value must be at least the mark (else at most)
    n: int  # how many cases it rests on

    @property
    def passed(self) -> bool:
        if np.isnan(self.value):
            return False
        return self.value >= self.mark if self.higher else self.value <= self.mark

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "about": self.about, "value": self.value, "mark": self.mark,
                "higher": self.higher, "n": self.n, "passed": self.passed}  # fmt: skip


def checks(accent: Accent, results: Sequence[dict[str, Any]]) -> list[Check]:
    rows = report.scored(accent, results)
    native = [r for r in rows if r["group"] in NATIVE]
    out = []

    good = [r for r in results if r["group"] in NATIVE and r["tier"] == "good"]
    refused = [r for r in good if r.get("code") in QUALITY]
    out.append(Check("natives-not-refused", "natives through good setups refused",
                     _share(refused, good), 0.0, False, len(good)))  # fmt: skip

    # A bad setup need not be refused (heavy echo can't be told from a big room's), but if it
    # is scored, the score must not mislead.
    bad = [r for r in results if r["group"] in NATIVE and r["tier"] == "bad"]
    misled = [s for s in _shifts(native, "bad") if s > BAD_SHIFT]
    out.append(Check("bad-setups-do-not-mislead", f"natives' takes through bad setups scored "
                     f"more than {BAD_SHIFT:g} points off the clean take",
                     _share(misled, bad), 0.05, False, len(bad)))  # fmt: skip

    clean = [r["schwazzle"] for r in native if r["tier"] == "good" and _is_clean(r)]
    out.append(Check("natives-score-high", "natives' median score, as recorded",
                     _median(clean), 90.0, True, len(clean)))  # fmt: skip

    shifts = _shifts(native, "good")
    out.append(Check("setup-changes-little", "points a good setup moves a native's score "
                     "(median)", _median(shifts), 5.0, False, len(shifts)))  # fmt: skip
    fair = _shifts(native, "fair")
    out.append(Check("fair-setup-changes-little", "points a fair setup moves a native's "
                     "score (median)", _median(fair), 10.0, False, len(fair)))  # fmt: skip

    rates = habit_rates(accent, results)
    reliable = {h.id for h in accent.habits if h.reliable}
    over = [h for h, r in rates.items() if h in reliable and r["native clean"][1] >= 20
            and r["native clean"][0] > r["tolerance"]]  # fmt: skip
    out.append(Check("habits-within-tolerance", "habits natives show more often than their "
                     "tolerance (as recorded)", len(over), 0, False, len(rates)))  # fmt: skip

    speakers = per_speaker(accent, [r for r in results if _is_clean(r)])
    nat = [s["schwazzle"] for s in speakers if s["group"] in NATIVE]
    learn = [s["schwazzle"] for s in speakers if s["group"] == "learner"]
    out.append(Check("learners-below-natives", "chance a native speaker scores above a "
                     "learner (AUC)", report.auc(nat, learn), 0.85, True,
                     len(nat) + len(learn)))  # fmt: skip

    experts = [s for s in speakers if s["expert"] is not None]
    rho = _spearman([s["schwazzle"] for s in experts], [s["expert"] for s in experts])
    out.append(Check("agrees-with-experts", "rank agreement with speechocean762's experts, "
                     "per speaker (Spearman)", rho, 0.5, True, len(experts)))  # fmt: skip
    lines = [r for r in rows if r.get("expert") and _is_clean(r)]
    rho = _spearman([r["schwazzle"] for r in lines], [r["expert"]["total"] for r in lines])
    out.append(Check("agrees-with-experts-per-line", "the same, per sentence",
                     rho, 0.3, True, len(lines)))  # fmt: skip
    return out


def habit_rates(accent: Accent, results: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each habit's share of chances that were hits, by who and through what setup:
    (rate, chances)."""
    slices: dict[str, Callable[[dict[str, Any]], bool]] = {
        "native clean": lambda r: r["group"] in NATIVE and _is_clean(r),
        "native good": lambda r: r["group"] in NATIVE and r["tier"] == "good" and not _is_clean(r),
        "native fair": lambda r: r["group"] in NATIVE and r["tier"] == "fair",
        "learner clean": lambda r: r["group"] == "learner" and _is_clean(r),
    }
    out: dict[str, dict[str, Any]] = {}
    for h in accent.habits:
        row: dict[str, Any] = {"tolerance": h.tolerance}
        for name, keep in slices.items():
            obs = [o for r in results if "observations" in r and keep(r)
                   for o in r["observations"] if o["habit"] == h.id]  # fmt: skip
            row[name] = (_share([o for o in obs if o["hit"]], obs), len(obs))
        out[h.id] = row
    return out


def per_speaker(accent: Accent, results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each speaker's lines judged together, as the habits session would: their score, and
    the experts' mean score where there is one."""
    session = accent.session
    assert session is not None
    by: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        if "observations" in r:
            by.setdefault(f"{r['source']}/{r['speaker']}", []).append(r)
    out = []
    for key, rs in by.items():
        seen = [(i, Observation.from_dict(o)) for i, r in enumerate(rs) for o in r["observations"]]
        standings = [
            habits.judge(h, [x for x in seen if x[1].habit == h.id],
                         confidence=session.confidence, min_items=session.min_items,
                         recognized=all(r["recognized"] for r in rs), progress=1.0)
            for h in accent.habits
        ]  # fmt: skip
        experts = [r["expert"]["total"] for r in rs if r.get("expert")]
        out.append({
            "speaker": key, "group": rs[0]["group"], "lines": len(rs),
            "schwazzle": habits.score(standings),
            "found": [s.habit.id for s in standings if s.state == "found"],
            "expert": float(np.mean(experts)) if experts else None,
        })  # fmt: skip
    return [s for s in out if s["schwazzle"] is not None]


def _is_clean(r: dict[str, Any]) -> bool:
    return str(r["trial"]).endswith("~clean")


def _shifts(rows: Sequence[dict[str, Any]], tier: str) -> list[float]:
    clean = {r["clip"]: r["schwazzle"] for r in rows if _is_clean(r)}
    return [abs(r["schwazzle"] - clean[r["clip"]]) for r in rows
            if r["tier"] == tier and not _is_clean(r) and r["clip"] in clean
            and r["schwazzle"] is not None and clean[r["clip"]] is not None]  # fmt: skip


def _share(part: Sequence[Any], whole: Sequence[Any]) -> float:
    return len(part) / len(whole) if whole else float("nan")


def _median(values: Sequence[float]) -> float:
    return float(median(values)) if values else float("nan")


def _spearman(a: Sequence[float], b: Sequence[float]) -> float:
    return float(spearmanr(a, b)[0]) if len(a) >= 5 else float("nan")


def markdown(accent: Accent, results: Sequence[dict[str, Any]], found: list[Check]) -> str:
    """TRIALS.md: the checks, then what they rest on."""
    lines = [
        "# Randomised bench",
        "",
        "Short phrases by Kokoro voices, LibriSpeech readers (natives) and speechocean762's",
        "Mandarin speakers (learners, scored by experts), as recorded and through random",
        "recording setups (bench/channel.py). Made by `uv run pytest -m bench`.",
        "",
        "| check | measures | value | pass mark | cases | |",
        "|---|---|---|---|---|---|",
    ]
    for c in found:
        sign = ">=" if c.higher else "<="
        lines.append(f"| {c.name} | {c.about} | {c.value:.2f} | {sign} {c.mark:g} | {c.n} | "
                     f"{'pass' if c.passed else '**fail**'} |")  # fmt: skip
    lines += ["", "## Refused takes, by setup", "", "| tier | trials | refused | why |",
              "|---|---|---|---|"]  # fmt: skip
    for tier in ("good", "fair", "bad"):
        here = [r for r in results if r["tier"] == tier]
        codes: dict[str, int] = {}
        for r in here:
            if "error" in r:
                codes[r.get("code", "?")] = codes.get(r.get("code", "?"), 0) + 1
        why = ", ".join(f"{k} {v}" for k, v in sorted(codes.items(), key=lambda kv: -kv[1]))
        lines.append(f"| {tier} | {len(here)} | {sum(codes.values())} | {why} |")
    rates = habit_rates(accent, results)
    cols = ["native clean", "native good", "native fair", "learner clean"]
    lines += ["", "## Habits: share of chances that were hits", "",
              "A habit's tolerance is how often natives may show it. Natives above it, or",
              "learners no higher than natives, mean the habit measures something else.", "",
              "| habit | tolerance | " + " | ".join(cols) + " |",
              "|---|---|" + "---|" * len(cols)]  # fmt: skip
    reliable = {h.id for h in accent.habits if h.reliable}
    for h, r in rates.items():
        cells = [f"{r[c][0]:.0%} ({r[c][1]})" if r[c][1] else "-" for c in cols]
        flag = " **over**" if r["native clean"][1] >= 20 and r["native clean"][0] > r[
            "tolerance"] else ""  # fmt: skip
        flag += "" if h in reliable else " (not counted)"
        lines.append(f"| {h}{flag} | {r['tolerance']:.0%} | " + " | ".join(cells) + " |")
    speakers = per_speaker(accent, [r for r in results if _is_clean(r)])
    lines += [
        "",
        "## Speakers, lines as recorded judged together",
        "",
        "| who | speakers | score p10 | median | p90 |",
        "|---|---|---|---|---|",
    ]
    for g in ("synthetic", "native", "learner"):
        v = [s["schwazzle"] for s in speakers if s["group"] == g]
        if v:
            q = np.percentile(v, [10, 50, 90])
            lines.append(f"| {g} | {len(v)} | {q[0]:.0f} | {q[1]:.0f} | {q[2]:.0f} |")
    experts = sorted((s["expert"], s["schwazzle"]) for s in speakers if s["expert"] is not None)
    if experts:
        lines += [
            "",
            "## speechocean762: experts' mean score against Schwazzle's",
            "",
            "| experts (0-10) | speakers | Schwazzle median |",
            "|---|---|---|",
        ]
        for lo, hi in ((0, 6), (6, 7), (7, 8), (8, 9), (9, 11)):
            v = [s for e, s in experts if lo <= e < hi]
            if v:
                lines.append(f"| {lo}-{min(hi, 10)} | {len(v)} | {median(v):.0f} |")
    return "\n".join(lines) + "\n"
