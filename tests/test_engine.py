import sys
import threading

import numpy as np
from pydub import AudioSegment

from engine import AudioEngine


def _make_sine_segment(freq_hz=440, sample_rate=44100, channels=2, duration_ms=500) -> AudioSegment:
    t = np.linspace(0, duration_ms / 1000.0, int(sample_rate * duration_ms / 1000.0), endpoint=False)
    wave = (0.5 * 32767 * np.sin(2 * np.pi * freq_hz * t)).astype(np.int16)
    if channels == 2:
        interleaved = np.column_stack((wave, wave * 0.5)).astype(np.int16).reshape(-1)
    else:
        interleaved = wave
    return AudioSegment(
        data=interleaved.tobytes(),
        sample_width=2,
        frame_rate=sample_rate,
        channels=channels,
    )


def test_config_models_are_all_valid_demucs():
    engine = AudioEngine("config.yaml")
    for key, info in engine.config["separation_models"].items():
        assert "spleeter" not in info["name"].lower(), f"{key} must not pass spleeter to demucs"


def test_apply_eq_handles_stereo_and_low_sample_rates():
    engine = AudioEngine("config.yaml")
    stereo_44k = _make_sine_segment(sample_rate=44100, channels=2)
    eq_stereo = engine.apply_eq(stereo_44k, low_gain=12.0, mid_gain=12.0, high_gain=12.0)
    assert eq_stereo.channels == 2
    assert len(eq_stereo) == len(stereo_44k)

    # Previously crashed with ValueError: Digital filter critical frequencies must be 0 < Wn < 1
    mono_16k = _make_sine_segment(sample_rate=16000, channels=1)
    eq_16k = engine.apply_eq(mono_16k, low_gain=3.0, mid_gain=0.0, high_gain=-3.0)
    assert eq_16k.frame_rate == 16000
    assert len(eq_16k) == len(mono_16k)


def test_silence_and_noise_gate_handle_silent_audio():
    engine = AudioEngine("config.yaml")
    silent = AudioSegment.silent(duration=1500, frame_rate=16000)
    trimmed = engine.apply_silence_trimming(silent)
    gated = engine.apply_noise_gate(silent, -40.0)
    assert len(trimmed) == 0
    assert len(gated) == len(silent)


def test_demucs_cmd_uses_sys_executable():
    engine = AudioEngine("config.yaml")
    cmd = engine._build_demucs_cmd("in.wav", "htdemucs", "cpu", True, "out")
    assert cmd[0] == sys.executable
    assert "--shifts" in cmd


def test_single_core_pipeline_without_separation(tmp_path):
    engine = AudioEngine("config.yaml")
    in_file = tmp_path / "sample.wav"
    _make_sine_segment(sample_rate=16000, channels=2).export(in_file, format="wav")
    out_path = engine.run_pipeline(
        str(in_file),
        {
            "use_separation": False,
            "separation_model": "demucs_fast",
            "use_eq": True,
            "eq_low": 2.0,
            "eq_mid": 0.0,
            "eq_high": 1.0,
            "use_gate": False,
            "gate_threshold": -40.0,
            "use_compression": True,
            "trim_silence": False,
            "output_format": "wav",
            "parallel_processing": False,
        },
        None,
        threading.Event(),
    )
    assert out_path.endswith(".wav")
