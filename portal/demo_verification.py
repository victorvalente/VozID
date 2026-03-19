#!/usr/bin/env python3
"""Headless verification demo — tests same-speaker ACCEPT and cross-speaker REJECT.

Picks audio files from LibriSpeech test-clean in Voice_DataBases and runs
them through the full VozID DSP + biometric pipeline.

Usage::

    PYTHONPATH=src:. python portal/demo_verification.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _PROJECT_ROOT / "src"

for _p in (_SRC_DIR, _PROJECT_ROOT):
    _p_str = str(_p)
    if _p_str not in sys.path:
        sys.path.insert(0, _p_str)


def _find_dataset_root() -> Path:
    """Locate the Voice_DataBases folder."""
    import os

    env_root = os.environ.get("VOZID_DATASET_ROOT_DIR")
    if env_root:
        return Path(env_root)
    # Sibling to VozID
    candidate = _PROJECT_ROOT.parent / "Voice_DataBases"
    if candidate.is_dir():
        return candidate
    raise FileNotFoundError(
        "Voice_DataBases not found. Set VOZID_DATASET_ROOT_DIR."
    )


def _find_speakers(librispeech_root: Path) -> dict[str, list[Path]]:
    """Find speaker directories in LibriSpeech layout."""
    speakers: dict[str, list[Path]] = {}
    ls_dir = librispeech_root / "LibriSpeech"

    if not ls_dir.is_dir():
        # Try flat layout
        ls_dir = librispeech_root

    for subset in sorted(ls_dir.iterdir()):
        if not subset.is_dir():
            continue
        for spk_dir in sorted(subset.iterdir()):
            if not spk_dir.is_dir():
                continue
            files = sorted(spk_dir.rglob("*.flac"))
            if files:
                speakers[spk_dir.name] = files

    return speakers


def _separator(char: str = "=", width: int = 70) -> str:
    return char * width


def run_demo() -> None:
    """Execute the same-speaker / cross-speaker verification demo."""
    print(_separator())
    print("  VozID Speaker Verification Demo")
    print(_separator())
    print()

    # 1. Locate dataset
    print("[1/5] Locating Voice_DataBases...")
    root = _find_dataset_root()
    ls_path = root / "speech_recognition" / "librispeech_test_clean"

    if not ls_path.is_dir():
        print(f"  ERROR: LibriSpeech test-clean not found at {ls_path}")
        print("  Run: python Voice_DataBases/scripts/download_all.py --dataset librispeech_test_clean")
        sys.exit(1)

    speakers = _find_speakers(ls_path)
    if len(speakers) < 2:
        print(f"  ERROR: Need at least 2 speakers, found {len(speakers)}")
        print(f"  Path: {ls_path}")
        sys.exit(1)

    print(f"  Found {len(speakers)} speakers in {ls_path}")

    # Pick 2 speakers, each with at least 2 utterances
    speaker_ids = [sid for sid, files in speakers.items() if len(files) >= 2]
    if len(speaker_ids) < 2:
        print("  ERROR: Need 2 speakers with >= 2 utterances each")
        sys.exit(1)

    spk_a, spk_b = speaker_ids[0], speaker_ids[1]
    spk_a_files = speakers[spk_a]
    spk_b_files = speakers[spk_b]

    print(f"  Speaker A: {spk_a} ({len(spk_a_files)} utterances)")
    print(f"  Speaker B: {spk_b} ({len(spk_b_files)} utterances)")
    print()

    # 2. Load VozID services
    print("[2/5] Loading VozID services (this may download ML models on first run)...")
    t_load = time.perf_counter()

    from config.settings import get_settings
    from vozid.api.dependencies import ServiceContainer

    settings = get_settings()
    services = ServiceContainer(settings)
    load_time = time.perf_counter() - t_load
    print(f"  Services loaded in {load_time:.1f}s")
    print(f"  Profile: {services.policy.profile_name or 'None (defaults)'}")
    print(f"  Threshold: {settings.biometrics.similarity_threshold}")
    print()

    # 3. Enroll Speaker A (using first utterance)
    print("[3/5] Enrolling Speaker A...")
    enroll_file = spk_a_files[0]
    print(f"  File: {enroll_file.name}")

    enroll_bytes = enroll_file.read_bytes()
    t0 = time.perf_counter()
    enroll_processed = services.dsp.process(enroll_bytes)
    enroll_embedding = services.encoder.extract_embedding(enroll_processed)
    enroll_ms = (time.perf_counter() - t0) * 1000

    print(f"  Duration: {enroll_processed.duration_sec:.2f}s")
    print(f"  Speech ratio: {enroll_processed.speech_ratio:.1%}")
    print(f"  Embedding dim: {enroll_embedding.embedding_dim}")
    print(f"  Latency: {enroll_ms:.0f} ms")
    print(f"  SHA-256: {enroll_processed.sha256_hex[:32]}...")
    print()

    enrollment_json = json.dumps(enroll_embedding.to_list())

    # 4. Same-speaker verification (Speaker A, different utterance)
    print("[4/5] Same-speaker verification (Speaker A → Speaker A)...")
    same_file = spk_a_files[1]
    print(f"  Probe file: {same_file.name}")

    same_bytes = same_file.read_bytes()
    t0 = time.perf_counter()
    outcome_same = services.orchestrator.run_verification(
        raw_bytes=same_bytes,
        enrollment_data=enrollment_json,
    )
    same_ms = (time.perf_counter() - t0) * 1000

    print(f"  Decision:    {outcome_same.overall_decision}")
    print(f"  Score:       {outcome_same.biometric_score:.4f}")
    print(f"  Raw cosine:  {outcome_same.biometric_raw_score:.4f}")
    print(f"  Threshold:   {outcome_same.biometric_threshold}")
    print(f"  Passed:      {outcome_same.overall_passed}")
    print(f"  Latency:     {same_ms:.0f} ms")

    if outcome_same.overall_passed:
        print("  >>> RESULT: ACCEPT (correct — same speaker)")
    else:
        print("  >>> RESULT: REJECT (UNEXPECTED — same speaker should pass!)")
    print()

    # 5. Cross-speaker verification (Speaker A enrollment, Speaker B probe)
    print("[5/5] Cross-speaker verification (Speaker A → Speaker B)...")
    cross_file = spk_b_files[0]
    print(f"  Probe file: {cross_file.name}")

    cross_bytes = cross_file.read_bytes()
    t0 = time.perf_counter()
    outcome_cross = services.orchestrator.run_verification(
        raw_bytes=cross_bytes,
        enrollment_data=enrollment_json,
    )
    cross_ms = (time.perf_counter() - t0) * 1000

    print(f"  Decision:    {outcome_cross.overall_decision}")
    print(f"  Score:       {outcome_cross.biometric_score:.4f}")
    print(f"  Raw cosine:  {outcome_cross.biometric_raw_score:.4f}")
    print(f"  Threshold:   {outcome_cross.biometric_threshold}")
    print(f"  Passed:      {outcome_cross.overall_passed}")
    print(f"  Latency:     {cross_ms:.0f} ms")

    if not outcome_cross.overall_passed:
        print("  >>> RESULT: REJECT (correct — different speaker)")
    else:
        print("  >>> RESULT: ACCEPT (UNEXPECTED — different speakers should fail!)")
    print()

    # Summary
    print(_separator())
    print("  DEMO SUMMARY")
    print(_separator())
    print(f"  Same-speaker:  {outcome_same.overall_decision} "
          f"(score={outcome_same.biometric_score:.4f}, threshold={outcome_same.biometric_threshold})")
    print(f"  Cross-speaker: {outcome_cross.overall_decision} "
          f"(score={outcome_cross.biometric_score:.4f}, threshold={outcome_cross.biometric_threshold})")
    print()

    both_correct = outcome_same.overall_passed and not outcome_cross.overall_passed
    if both_correct:
        print("  All tests PASSED: system correctly accepts same-speaker")
        print("  and rejects different-speaker audio.")
    else:
        print("  WARNING: Not all tests produced expected results.")
        if not outcome_same.overall_passed:
            print("    - Same-speaker verification FAILED (expected ACCEPT)")
        if outcome_cross.overall_passed:
            print("    - Cross-speaker verification PASSED (expected REJECT)")

    print(_separator())


if __name__ == "__main__":
    run_demo()
