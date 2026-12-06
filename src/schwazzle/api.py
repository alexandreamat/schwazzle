"""Entry points for every front end: the CLI today, a web backend later.

Front ends only parse input and format output; the work happens here. Results are plain
dataclasses with a `to_dict()` that is JSON-ready.
"""

from pathlib import Path

from schwazzle.align import align_mfa, read_textgrid
from schwazzle.measure import Analysis, analyze


def analyze_recording(
    audio: Path,
    text: str | None = None,
    *,
    alignment: Path | None = None,
    save_alignment: Path | None = None,
    formant_ceiling: float | None = None,
) -> Analysis:
    """Step 1: measure every phone of `audio`. Give the transcript `text` to align with
    MFA, or an existing TextGrid `alignment` (faster; also how a hand-corrected one goes in).
    """
    if alignment is not None:
        aligned = read_textgrid(alignment)
    elif text is not None and text.strip():
        aligned = align_mfa(audio, text, save_to=save_alignment)
    else:
        raise ValueError("need the transcript or an alignment")
    return analyze(audio, aligned, formant_ceiling=formant_ceiling)
