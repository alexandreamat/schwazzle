"""A long-running Montreal Forced Aligner, run with the MFA environment's own Python
(align.py starts it; schwazzle never imports MFA).

`mfa align_one` loads the acoustic model, the dictionary and its lexicon graphs on every
call: about 4 seconds of a 4.5 second alignment. This worker loads them once, then aligns
one recording per request, the way align_one does it.

Protocol, one JSON object per line: the first line out is {"ready": true}; then each
request {"wav": path, "text": text, "out": TextGrid path} is answered with {"ok": true} or
{"ok": false, "error": message}. Anything MFA prints goes to stderr.

With a G2P model, words missing from the dictionary get a pronunciation guessed from their
spelling, added to the loaded dictionary for later requests too.

Usage: python worker.py ACOUSTIC_MODEL DICTIONARY [G2P_MODEL]
"""

import json
import os
import sys
import traceback
from pathlib import Path


def main() -> None:
    channel = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr  # keep MFA's prints off the protocol

    from kalpy.aligner import KalpyAligner
    from kalpy.decoder.training_graphs import TrainingGraphCompiler
    from kalpy.feat.cmvn import CmvnComputer
    from kalpy.fstext.lexicon import HierarchicalCtm, LexiconCompiler, Pronunciation
    from kalpy.utterance import Segment
    from kalpy.utterance import Utterance as KalpyUtterance
    from montreal_forced_aligner import config
    from montreal_forced_aligner.alignment import PretrainedAligner
    from montreal_forced_aligner.command_line.utils import validate_model_arg
    from montreal_forced_aligner.corpus.classes import FileData
    from montreal_forced_aligner.data import BRACKETED_WORD, CUTOFF_WORD, LAUGHTER_WORD, OOV_WORD
    from montreal_forced_aligner.dictionary.mixins import (
        DEFAULT_BRACKETS,
        DEFAULT_CLITIC_MARKERS,
        DEFAULT_COMPOUND_MARKERS,
        DEFAULT_PUNCTUATION,
        DEFAULT_WORD_BREAK_MARKERS,
    )
    from montreal_forced_aligner.g2p.generator import PyniniGenerator
    from montreal_forced_aligner.online.alignment import tokenize_utterance_text
    from montreal_forced_aligner.tokenization.simple import SimpleTokenizer

    config.load_configuration()
    acoustic = validate_model_arg(sys.argv[1], "acoustic")
    dictionary = validate_model_arg(sys.argv[2], "dictionary")
    params = acoustic.parameters
    lexicon = LexiconCompiler(
        disambiguation=False,
        silence_probability=params["silence_probability"],
        initial_silence_probability=params["initial_silence_probability"],
        final_silence_correction=params["final_silence_correction"],
        final_non_silence_correction=params["final_non_silence_correction"],
        silence_phone=params["optional_silence_phone"],
        oov_phone=params["oov_phone"],
        position_dependent_phones=params["position_dependent_phones"],
        phones=params["non_silence_phones"],
        ignore_case=True,
    )
    lexicon.load_pronunciations(dictionary.path)
    lexicon.create_fsts()
    lexicon.clear()
    tokenizer = SimpleTokenizer(  # as align_one --no_tokenization: words as the dictionary has them
        word_table=lexicon.word_table,
        word_break_markers=DEFAULT_WORD_BREAK_MARKERS,
        punctuation=DEFAULT_PUNCTUATION,
        clitic_markers=DEFAULT_CLITIC_MARKERS,
        compound_markers=DEFAULT_COMPOUND_MARKERS,
        brackets=DEFAULT_BRACKETS,
        laughter_word=LAUGHTER_WORD,
        oov_word=OOV_WORD,
        bracketed_word=BRACKETED_WORD,
        cutoff_word=CUTOFF_WORD,
        ignore_case=True,
    )
    g2p = None
    if len(sys.argv) > 3:
        g2p = PyniniGenerator(
            g2p_model=validate_model_arg(sys.argv[3], "g2p"), num_pronunciations=1
        )
        g2p.setup()

    def guess_unknown(text: str) -> None:
        added = False
        for word in tokenizer(text).normalized_text.split():
            if g2p is None or lexicon.word_table.member(word):
                continue
            guesses = g2p.rewriter(word)
            if guesses:
                pron = Pronunciation(word, guesses[0].pronunciation, None, None, None, None, None)
                lexicon.add_pronunciation(pron)
                added = True
        if added:  # the graph compiler holds a copy of the old lexicon graph: rebuild it
            lexicon.fst.arcsort("olabel")
            lexicon.align_fst.arcsort("olabel")
            aligner.graph_compiler = TrainingGraphCompiler(
                acoustic.model_path, acoustic.tree_path, lexicon
            )

    c = PretrainedAligner.parse_parameters(None, {}, [])
    keys = ["beam", "retry_beam", "acoustic_scale", "transition_scale", "self_loop_scale"]
    aligner = KalpyAligner(acoustic, lexicon, **{k: v for k, v in c.items() if k in keys})
    channel.write(json.dumps({"ready": True}) + "\n")

    for request in sys.stdin:
        try:
            job = json.loads(request)
            wav, lab, out = Path(job["wav"]), Path(job["out"]).with_suffix(".lab"), Path(job["out"])
            lab.write_text(job["text"].strip() + "\n", encoding="utf-8")
            file = FileData.parse_file(wav.stem, wav, lab, "", 0)
            ctm = HierarchicalCtm([])
            utterances = []
            for u in file.utterances:
                seg = Segment(wav, u.begin, u.end, u.channel)
                guess_unknown(u.text)
                text = tokenize_utterance_text(u.text, lexicon, tokenizer, None)
                utt = KalpyUtterance(seg, text)
                utt.generate_mfccs(acoustic.mfcc_computer)
                utterances.append(utt)
            cmvn = CmvnComputer().compute_cmvn_from_features([u.mfccs for u in utterances])
            for utt in utterances:
                utt.apply_cmvn(cmvn)
                ctm.word_intervals.extend(aligner.align_utterance(utt).word_intervals)
            ctm.export_textgrid(
                out, file_duration=file.wav_info.duration, output_format="long_textgrid"
            )
            answer = {"ok": True}
        except Exception as e:  # report and carry on with the next request
            traceback.print_exc()
            answer = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        channel.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()
