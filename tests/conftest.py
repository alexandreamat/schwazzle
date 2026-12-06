from pathlib import Path

DATA = Path(__file__).parent / "data"
# CMU ARCTIC arctic_a0007 (licence: data/COPYING.cmu_arctic), aligned by MFA 3.4.5 with the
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
