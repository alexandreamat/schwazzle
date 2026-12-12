import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from schwazzle.accent import Accent, load
from schwazzle.align import Alignment, read_textgrid
from schwazzle.api import Practice
from schwazzle.recognize import Heard, Recognition

DATA = Path(__file__).parent / "data"
# CMU ARCTIC arctic_a0007 (license: data/COPYING.cmu_arctic), aligned by MFA 3.4.5 with the
# english_us_arpa models.
SAMPLE_WAV = DATA / "arctic_a0007.wav"
SAMPLE_TEXTGRID = DATA / "arctic_a0007.TextGrid"
SAMPLE_TEXT = (DATA / "arctic_a0007.txt").read_text().strip()


def write_textgrid(path: Path, tiers: dict[str, list[tuple[float, float, str]]]) -> Path:
    """A minimal long-format TextGrid with the given interval tiers."""
    end = max(iv[1] for ivs in tiers.values() for iv in ivs)
    lines = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        f"xmin = 0\nxmax = {end}\ntiers? <exists>\nsize = {len(tiers)}\nitem []:",
    ]
    for n, (name, ivs) in enumerate(tiers.items(), 1):
        lines += [
            f"item [{n}]:",
            f'class = "IntervalTier"\nname = "{name}"\nxmin = 0\nxmax = {end}',
            f"intervals: size = {len(ivs)}",
        ]
        for k, (a, b, label) in enumerate(ivs, 1):
            lines.append(f'intervals [{k}]:\nxmin = {a}\nxmax = {b}\ntext = "{label}"')
    path.write_text("\n".join(lines) + "\n")
    return path


class Fakes:
    def __init__(self) -> None:
        self.synthesized = 0
        self.scored = 0
        self.mishear: dict[int, str] = {}  # phone index -> what is heard in your recording
        self.ref_mishear: dict[int, str] = {}  # and in the reference's ("": nothing)
        self.your_textgrid: Path | None = None  # the alignment of your recordings, if not
        # the sample's

    def recognize(self, wav: Path, accent: Accent) -> Recognition:
        """Hears the sample's phones exactly; in your recording, `mishear` swaps some (and
        gives the expected sound no chance), in the reference's, `ref_mishear` ("": not
        heard at all)."""
        phones = read_textgrid(SAMPLE_TEXTGRID).phones
        yours = "attempts" in wav.parts
        swaps = self.mishear if yours else self.ref_mishear
        said = [(swaps.get(i, accent.phone(p.label).ipa), p) for i, p in enumerate(phones)]
        heard = tuple(Heard(ipa, p.start, p.end, 0) for ipa, p in said if ipa)
        return Recognition(heard, ("a",), np.zeros((1000, 1), np.float16))

    def probability(self, x: np.ndarray) -> float:
        """A stand-in accent classifier: louder is "more American"."""
        self.scored += 1
        return float(min(1.0, np.abs(x).mean() * 20))

    def accents(self, x: np.ndarray) -> dict[str, float]:
        """The same stand-in, as a probability for each of three accents."""
        p = self.probability(x)
        return {"American": p, "Spanish": 0.7 * (1 - p), "Latin American": 0.3 * (1 - p)}

    def synthesize(self, text: str, dst: Path, voice: str, lang: str) -> None:
        self.synthesized += 1
        shutil.copyfile(SAMPLE_WAV, dst)

    def align(self, wav: Path, text: str, save_to: Path, accent: Accent) -> Alignment:
        yours = self.your_textgrid if "attempts" in save_to.parts else None
        shutil.copyfile(yours or SAMPLE_TEXTGRID, save_to)
        return read_textgrid(save_to)


@pytest.fixture
def fakes() -> Fakes:
    return Fakes()


@pytest.fixture
def practice(tmp_path: Path, fakes: Fakes) -> Practice:
    return Practice(
        tmp_path,
        replace(load(), panel_voices=()),  # the live targets from the two voices: faster
        synthesize=fakes.synthesize,
        align=fakes.align,
        recognize=fakes.recognize,
        probability=fakes.probability,
        accents=fakes.accents,
        pronunciations={},  # habits lines at random
    )
