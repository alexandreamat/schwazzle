"""How well the accent score works: at the top of README.md, a chart (docs/status.png) and the
numbers between the README's status markers; for the bench page (benchview.py), every
speaker's listeners' rating and left-out score in the bench's cache (fit.json). Written by
bench/fit.py after each fit."""

import datetime
import itertools
import json
import re
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from bench.corpus import CACHE
from schwazzle import distance, scoring
from schwazzle.scoring import Sample

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
CHART = ROOT / "docs" / "status.png"
START, END = "<!-- status:start -->", "<!-- status:end -->"
NATIVE, LEARNER, INK, MUTED = "#138a64", "#5e56c8", "#1f1f24", "#6b6b76"


def write(model: scoring.Model, samples: Sequence[Sample]) -> None:
    """Draw the chart, put the numbers into README.md and the speakers into fit.json."""
    _speakers(model, samples)
    left_out: dict[str, float] = model.fitted["left_out"]
    natives = [left_out[s[0]] for s in samples if s[3] and s[0] in left_out]
    native_target = float(np.mean([s[2] for s in samples if s[3] and s[2] is not None]))
    rated = [(left_out[s[0]], float(s[2])) for s in samples if not s[3] and s[2] is not None]
    mine, theirs = np.array([m for m, _ in rated]), np.array([t for _, t in rated])
    pairs = [
        (a, b) for a, b in itertools.combinations(range(len(rated)), 2) if theirs[a] != theirs[b]
    ]
    agree = np.mean([(mine[a] - mine[b]) * (theirs[a] - theirs[b]) > 0 for a, b in pairs])
    alone = _alone(samples)
    _chart(mine, theirs, natives, native_target, model.fitted)
    names = {d.id: d.name for d in distance.DIMENSIONS}
    shares = sorted(model.fitted["shares"].items(), key=lambda kv: -kv[1])
    f = model.fitted
    lines = [
        START,
        f"## Where it stands ({datetime.date.today():%B %Y})",
        "",
        "*Written by `bench/fit.py` each time the score is fitted.*",
        "",
        "![How well the score agrees with American listeners](docs/status.png)",
        "",
        "**Does the score rank learners the way American listeners do?** Tested on "
        f"{len(rated)} learners and {len(natives)} American natives reading “Please call "
        "Stella” (Speech Accent Archive), rated 1 to 7 by 1,143 American listeners "
        "(Wieling et al. 2014). Every speaker is scored by a fit that never saw them.",
        "",
        f"- **{agree:.0%} of pairs of learners** come out in the listeners' order "
        "(50% would be a coin toss).",
        f"- **Correlation r = {f['learners_left_out_r']:.2f}** with the listeners' ratings "
        "(1: same order and spacing, 0: no relation); rank correlation "
        f"ρ = {f['learners_left_out_rho']:.2f}.",
        f"- **Natives:** the median native scores {np.median(natives):.0f}; one in ten "
        f"scores below {np.percentile(natives, 10):.0f}. The listeners put every American "
        "native near the top, so this is the weakest point.",
        "",
        "**What the score is made of** (its share of a learner's gap to native, and how well "
        "that measure alone ranks learners, ρ):",
        "",
        *[f"- {names[k]}: {v:.0%} (ρ alone {alone[k]:.2f})" for k, v in shares],
        END,
    ]
    text = README.read_text(encoding="utf-8")
    block = "\n".join(lines)
    if START in text:
        text = re.sub(re.escape(START) + ".*?" + re.escape(END), lambda _: block, text, flags=re.S)
    else:
        head, _, rest = text.partition("\n## ")
        text = f"{head}\n{block}\n\n## {rest}"
    README.write_text(text, encoding="utf-8")


def _alone(samples: Sequence[Sample]) -> dict[str, float]:
    """Each measure on its own against the learners' ratings: how much worse the measure,
    how much less native they were rated (Spearman, sign flipped: higher is better)."""
    out = {}
    for d in distance.DIMENSIONS:
        xy = [
            (x, float(s[2]))
            for s in samples
            if not s[3] and s[2] is not None and (x := s[1].get(d.id)) is not None
        ]
        out[d.id] = -float(spearmanr([x for x, _ in xy], [y for _, y in xy])[0])
    return out


def _chart(
    mine: np.ndarray,
    theirs: np.ndarray,
    natives: list[float],
    native_target: float,
    fitted: dict[str, object],
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK})
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    ax.scatter(theirs, mine, s=14, color=LEARNER, alpha=0.7, linewidths=0, label="Learners")
    x = np.full(len(natives), native_target) + np.linspace(-1.5, 1.5, len(natives))
    ax.scatter(x, natives, s=14, color=NATIVE, alpha=0.8, linewidths=0, label="American natives")
    ax.plot([0, 100], [0, 100], color=MUTED, lw=1, ls="--", label="Perfect agreement")
    ax.set(xlim=(-3, 105), ylim=(-3, 105), xticks=range(0, 101, 20), yticks=range(0, 101, 20))
    ax.set_xlabel("American listeners' rating (%, 1 to 7 scaled to 0 to 100)")
    ax.set_ylabel("Schwazzle score (%)")
    r = fitted["learners_left_out_r"]
    ax.set_title(f"Schwazzle score against the listeners (learners r = {r:.2f})", color=INK)
    ax.grid(color="#e4e4ea", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    CHART.parent.mkdir(exist_ok=True)
    fig.savefig(CHART)
    plt.close(fig)


def _speakers(model: scoring.Model, samples: Sequence[Sample]) -> None:
    """fit.json: the fit's summary and, per speaker, who they are, the listeners' rating (%),
    the score from a fit that never saw them, their raw distances and their take."""
    about: dict[str, dict[str, object]] = {}
    for folder in ("clean", "rated"):
        for path in sorted((CACHE / "results" / folder).glob("*.json")):
            r = json.loads(path.read_text(encoding="utf-8"))
            about[str(r["speaker"])] = {k: r.get(k) for k in ("language", "sex", "attempt")}
    left_out: dict[str, float] = model.fitted["left_out"]
    speakers = [
        {"speaker": s, "group": "native" if native else "learner"}
        | about.get(s, {})
        | {"rating": round(float(y), 1), "score": left_out.get(s), "distances": raw}
        for s, raw, y, native in samples
        if y is not None
    ]
    fitted = {k: v for k, v in model.fitted.items() if k != "left_out"}
    out = {"fitted": fitted, "spread": model.spread, "alone": _alone(samples)}
    (CACHE / "fit.json").write_text(json.dumps(out | {"speakers": speakers}), encoding="utf-8")
