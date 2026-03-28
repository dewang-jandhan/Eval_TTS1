# ============================================================
# Hindi TTS Evaluation Suite — Fine-tuned SpeechT5
# Dewang-Ji/speecht5_finetuned_hindi_devanagari_03
# ============================================================
# pip install librosa soundfile jiwer pesq openai-whisper
# ============================================================

import re, time, json
import numpy as np
import torch
import soundfile as sf
import librosa
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

# ── Your pipeline imports ───────────────────────────────────
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
from datasets import load_from_disk
from pyannote.audio import Model, Inference
from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
from num_to_words import num_to_word


# ═══════════════════════════════════════════════════════════
# 1. SETUP  (paste your existing setup here)
# ═══════════════════════════════════════════════════════════

FINETUNED_REPO = "Dewang-Ji/speecht5_finetuned_hindi_devanagari_03"
SAMPLE_RATE    = 16000
device         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Models
processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
model_inf = SpeechT5ForTextToSpeech.from_pretrained(FINETUNED_REPO).to(device)
vocoder   = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(device)

# Dataset (your pre-computed embeddings)
dataset = load_from_disk("/kaggle/working/audio_embeddings_dataset")

# Pyannote speaker embedding model
pyannote_model = Model.from_pretrained("pyannote/embedding").to(device)
inference      = Inference(pyannote_model, window="whole", device=device)

# Normalizer
factory    = IndicNormalizerFactory()
normalizer = factory.get_normalizer("hi")

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

print("✅ All models loaded for evaluation")


# ═══════════════════════════════════════════════════════════
# 2. YOUR EXACT PIPELINE FUNCTIONS
# ═══════════════════════════════════════════════════════════

def normalize_numbers(text: str) -> str:
    def replace(match):
        try:
            return num_to_word(int(match.group()), lang="hi")
        except:
            return match.group()
    return re.sub(r"\d+", replace, text)


def normalize_text(text: str) -> str:
    text = normalizer.normalize(text)
    text = text.translate(DEVANAGARI_DIGITS)
    text = normalize_numbers(text)
    text = transliterate(text, sanscript.DEVANAGARI, sanscript.ITRANS)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = " ".join(text.split())
    return text


def create_speaker_embedding(waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    waveform_tensor = torch.from_numpy(waveform).float().to(device) \
        if isinstance(waveform, np.ndarray) else waveform.float().to(device)
    if waveform_tensor.ndim == 1:
        waveform_tensor = waveform_tensor.unsqueeze(0)
    audio_data = {"waveform": waveform_tensor, "sample_rate": sample_rate}
    with torch.no_grad():
        embedding = inference(audio_data)
        if isinstance(embedding, torch.Tensor):
            embedding = embedding.cpu().numpy()
    return embedding


def tts(text: str, speaker_idx: int = 0) -> np.ndarray:
    """Generate speech using your fine-tuned pipeline."""
    normalized = normalize_text(text)
    inputs     = processor(text=normalized, return_tensors="pt").to(device)
    spk_emb    = torch.tensor(
        dataset[speaker_idx]["speaker_embeddings"]
    ).unsqueeze(0).to(device)
    with torch.no_grad():
        speech = model_inf.generate_speech(
            inputs["input_ids"], spk_emb, vocoder=vocoder
        )
    return speech.cpu().numpy()


# ═══════════════════════════════════════════════════════════
# 3. EVALUATION METRICS
# ═══════════════════════════════════════════════════════════

@dataclass
class EvalResult:
    text:                   str
    normalized_text:        str
    speaker_idx:            int
    duration_sec:           float
    rtf:                    float    # Real-Time Factor  <1 = good
    rms_energy:             float    # Loudness
    silence_ratio:          float    # Fraction of silence frames
    pitch_mean_hz:          float    # Mean F0
    pitch_std_hz:           float    # Pitch variation (expressiveness)
    spectral_centroid_mean: float    # Audio brightness
    speaker_sim:            Optional[float] = None  # Cosine sim to reference speaker
    wer:                    Optional[float] = None  # Word Error Rate (Whisper)
    pesq_score:             Optional[float] = None  # Perceptual quality
    error:                  Optional[str]   = None


# ── Metric helpers ──────────────────────────────────────────

def get_rtf(text: str, speaker_idx: int):
    t0    = time.perf_counter()
    audio = tts(text, speaker_idx)
    t1    = time.perf_counter()
    dur   = len(audio) / SAMPLE_RATE
    rtf   = (t1 - t0) / dur
    return audio, dur, rtf


def get_silence_ratio(audio: np.ndarray, threshold_db: float = -40.0) -> float:
    rms    = librosa.feature.rms(y=audio, frame_length=512, hop_length=256)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=np.max(rms + 1e-9))
    return float(np.mean(rms_db < threshold_db))


def get_pitch_stats(audio: np.ndarray):
    f0, voiced, _ = librosa.pyin(audio, fmin=50, fmax=500, sr=SAMPLE_RATE)
    voiced_f0     = f0[~np.isnan(f0)] if f0 is not None else np.array([])
    if len(voiced_f0) == 0:
        return 0.0, 0.0
    return float(np.mean(voiced_f0)), float(np.std(voiced_f0))


def get_spectral_centroid(audio: np.ndarray) -> float:
    return float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=SAMPLE_RATE)))


def get_speaker_similarity(
    generated_audio: np.ndarray,
    reference_speaker_idx: int
) -> float:
    """
    Cosine similarity between generated audio embedding
    and the reference speaker embedding from your dataset.
    Range: -1 to 1  (>0.85 = good match)
    """
    gen_emb = create_speaker_embedding(generated_audio).flatten()
    ref_emb = np.array(dataset[reference_speaker_idx]["speaker_embeddings"]).flatten()
    cos_sim = float(
        np.dot(gen_emb, ref_emb) /
        (np.linalg.norm(gen_emb) * np.linalg.norm(ref_emb) + 1e-9)
    )
    return cos_sim


def get_wer_whisper(audio: np.ndarray, reference_hindi: str) -> Optional[float]:
    """Transcribe with Whisper and compute WER vs original Devanagari."""
    try:
        import whisper
        from jiwer import wer
        m      = whisper.load_model("small")
        result = m.transcribe(audio.astype(np.float32), language="hi")
        hyp    = result["text"].strip()
        score  = wer(reference_hindi, hyp)
        print(f"    Whisper : {hyp}")
        print(f"    WER     : {score:.3f}")
        return score
    except ImportError:
        print("    [WER] pip install openai-whisper jiwer")
        return None


def get_pesq(ref_audio: np.ndarray, deg_audio: np.ndarray) -> Optional[float]:
    try:
        from pesq import pesq
        n     = min(len(ref_audio), len(deg_audio))
        score = pesq(SAMPLE_RATE, ref_audio[:n], deg_audio[:n], "wb")
        return float(score)
    except ImportError:
        print("    [PESQ] pip install pesq")
        return None
    except Exception as e:
        print(f"    [PESQ] {e}")
        return None


# ═══════════════════════════════════════════════════════════
# 4. SINGLE + BATCH EVALUATION
# ═══════════════════════════════════════════════════════════

def evaluate_single(
    text:          str,
    speaker_idx:   int            = 0,
    output_dir:    str            = "eval_outputs",
    run_wer:       bool           = False,
    reference_wav: Optional[str]  = None,
    save_audio:    bool           = True,
) -> EvalResult:

    Path(output_dir).mkdir(exist_ok=True)
    norm = normalize_text(text)

    print(f"\n{'─'*65}")
    print(f"  Text       : {text[:70]}{'...' if len(text)>70 else ''}")
    print(f"  Normalized : {norm[:70]}{'...' if len(norm)>70 else ''}")
    print(f"  Speaker    : {speaker_idx}")

    try:
        # Generate
        audio, dur, rtf = get_rtf(text, speaker_idx)
        print(f"  Duration   : {dur:.2f}s  |  RTF: {rtf:.3f}  {'✅' if rtf < 1 else '⚠️ slow'}")

        if save_audio:
            slug = re.sub(r"\W+", "_", text[:30])
            path = f"{output_dir}/{slug}_spk{speaker_idx}.wav"
            sf.write(path, audio, SAMPLE_RATE)
            print(f"  Saved      : {path}")

        # Acoustic metrics
        rms   = float(np.sqrt(np.mean(audio**2)))
        sil   = get_silence_ratio(audio)
        p_m, p_s = get_pitch_stats(audio)
        sc    = get_spectral_centroid(audio)

        print(f"  RMS        : {rms:.5f}")
        print(f"  Silence    : {sil*100:.1f}%  {'⚠️ too much silence' if sil > 0.4 else '✅'}")
        print(f"  Pitch      : mean={p_m:.1f}Hz  std={p_s:.1f}Hz  {'⚠️ monotone' if p_s < 10 else '✅'}")
        print(f"  Brightness : {sc:.1f}Hz")

        # Speaker similarity (uses pyannote — your existing model)
        sim = get_speaker_similarity(audio, speaker_idx)
        print(f"  Spk sim    : {sim:.4f}  {'✅ good match' if sim > 0.75 else '⚠️ low similarity'}")

        # Optional WER
        wer_score = get_wer_whisper(audio, text) if run_wer else None

        # Optional PESQ
        pesq_score = None
        if reference_wav:
            ref, _ = librosa.load(reference_wav, sr=SAMPLE_RATE)
            pesq_score = get_pesq(ref, audio)
            print(f"  PESQ       : {pesq_score:.3f}" if pesq_score else "  PESQ: unavailable")

        return EvalResult(
            text=text, normalized_text=norm, speaker_idx=speaker_idx,
            duration_sec=dur, rtf=rtf,
            rms_energy=rms, silence_ratio=sil,
            pitch_mean_hz=p_m, pitch_std_hz=p_s,
            spectral_centroid_mean=sc,
            speaker_sim=sim,
            wer=wer_score, pesq_score=pesq_score,
        )

    except Exception as e:
        print(f"  ❌ ERROR: {e}")
        return EvalResult(
            text=text, normalized_text=norm, speaker_idx=speaker_idx,
            duration_sec=0, rtf=0, rms_energy=0, silence_ratio=0,
            pitch_mean_hz=0, pitch_std_hz=0, spectral_centroid_mean=0,
            error=str(e)
        )


def evaluate_batch(
    test_cases:  list,
    output_dir:  str  = "eval_outputs",
    run_wer:     bool = False,
    save_report: bool = True,
) -> list:

    results = [
        evaluate_single(
            text        = c["text"],
            speaker_idx = c.get("speaker_idx", 0),
            output_dir  = output_dir,
            run_wer     = run_wer,
        )
        for c in test_cases
    ]

    # ── Summary ─────────────────────────────────────────────
    ok = [r for r in results if not r.error]
    print(f"\n{'═'*65}")
    print("SUMMARY")
    print(f"{'═'*65}")
    print(f"{'#':<4}{'SPK':<5}{'RTF':<8}{'Sil%':<8}{'Pitch':<10}{'SpkSim':<10}")
    print(f"{'─'*65}")
    for i, r in enumerate(results):
        if r.error:
            print(f"{i:<4} ❌ {r.error[:55]}")
        else:
            print(f"{i:<4}{r.speaker_idx:<5}{r.rtf:<8.3f}"
                  f"{r.silence_ratio*100:<8.1f}{r.pitch_mean_hz:<10.1f}"
                  f"{r.speaker_sim:<10.4f}")

    if ok:
        print(f"\n  Avg RTF         : {np.mean([r.rtf for r in ok]):.3f}")
        print(f"  Avg Pitch (Hz)  : {np.mean([r.pitch_mean_hz for r in ok]):.1f}")
        print(f"  Avg Silence %   : {np.mean([r.silence_ratio for r in ok])*100:.1f}%")
        print(f"  Avg Spk Sim     : {np.mean([r.speaker_sim for r in ok if r.speaker_sim]):.4f}")

    if save_report:
        path = f"{output_dir}/eval_report.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in results], f, ensure_ascii=False, indent=2)
        print(f"\n  Report saved: {path}")

    return results


# ═══════════════════════════════════════════════════════════
# 5. SPEAKER COMPARISON  — same text across multiple speakers
# ═══════════════════════════════════════════════════════════

def compare_speakers(
    text:         str,
    speaker_idxs: list = [0, 1, 2],
    output_dir:   str  = "eval_outputs",
):
    """Run the same text through multiple speakers and compare."""
    print(f"\n{'═'*65}")
    print(f"SPEAKER COMPARISON")
    print(f"Text: {text}")
    print(f"{'═'*65}")

    cases   = [{"text": text, "speaker_idx": i} for i in speaker_idxs]
    results = evaluate_batch(cases, output_dir=output_dir, save_report=False)

    print(f"\n  {'SPK':<6}{'RTF':<8}{'Pitch':<10}{'PitchStd':<12}{'SpkSim':<10}")
    print(f"  {'─'*50}")
    for r in results:
        if not r.error:
            print(f"  {r.speaker_idx:<6}{r.rtf:<8.3f}{r.pitch_mean_hz:<10.1f}"
                  f"{r.pitch_std_hz:<12.1f}{r.speaker_sim:<10.4f}")
    return results


# ═══════════════════════════════════════════════════════════
# 6. TEST CASES
# ═══════════════════════════════════════════════════════════

TEST_CASES = [
    # Basic greeting
    {"text": "नमस्ते, मेरा नाम राम है।",                               "speaker_idx": 0},
    # Numbers → num_to_word
    {"text": "भारत में 28 राज्य हैं।",                                  "speaker_idx": 0},
    # Devanagari digits
    {"text": "आज तापमान ३२ डिग्री है।",                                 "speaker_idx": 0},
    # Long emotional sentence
    {"text": "मैं अक्सर सोचती हूँ कि हम अपनी पूरी ज़िंदगी दूसरों की "
             "उम्मीदों पर खरा उतरने में ही क्यों बिता देती हैं?",      "speaker_idx": 0},
    # Question + punctuation
    {"text": "क्या तुम जानते हो? हाँ! मुझे पता है।",                   "speaker_idx": 0},
    # Technical vocab
    {"text": "कृत्रिम बुद्धिमत्ता का विकास हो रहा है।",                "speaker_idx": 0},
    # Different speaker — same text as first
    {"text": "नमस्ते, मेरा नाम राम है।",                               "speaker_idx": 1},
]


# ═══════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Full batch evaluation
    results = evaluate_batch(
        test_cases  = TEST_CASES,
        output_dir  = "eval_outputs",
        run_wer     = False,   # flip to True if Whisper is installed
        save_report = True,
    )

    # Speaker comparison on one sentence
    compare_speakers(
        text         = "नमस्ते, आप कैसे हैं?",
        speaker_idxs = [0, 1, 2],
        output_dir   = "eval_outputs",
    )
