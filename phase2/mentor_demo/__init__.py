"""Mentor demonstration engines (R1 streaming triage / R2 blind benchmark)."""

try:  # R1 engine may still be under construction; keep the package importable for R2/UI.
    from .r1_engine import (  # noqa: F401
        CLASSIFICATION_LIVE_SDR,
        CLASSIFICATION_RECORDED_OTA_REPLAY,
        CLASSIFICATION_SYNTHETIC_TEST_CAPTURE,
        R1StreamingTriageEngine,
        SourceSpec,
        default_r1_source_specs,
        load_ota_manifest,
        make_iq_file_spec,
        make_live_sdr_spec,
        make_recorded_ota_spec,
        make_sigmf_capture_spec,
        make_synthetic_test_capture_spec,
        make_wav_file_spec,
        probe_live_sdr,
        render_waveform_png,
        run_r1_demo,
        source_spec_from_dict,
        write_measurements_json,
    )

    __all__ = [
        "CLASSIFICATION_LIVE_SDR",
        "CLASSIFICATION_RECORDED_OTA_REPLAY",
        "CLASSIFICATION_SYNTHETIC_TEST_CAPTURE",
        "R1StreamingTriageEngine",
        "SourceSpec",
        "default_r1_source_specs",
        "load_ota_manifest",
        "make_iq_file_spec",
        "make_live_sdr_spec",
        "make_recorded_ota_spec",
        "make_sigmf_capture_spec",
        "make_synthetic_test_capture_spec",
        "make_wav_file_spec",
        "probe_live_sdr",
        "render_waveform_png",
        "run_r1_demo",
        "source_spec_from_dict",
        "write_measurements_json",
    ]
except Exception:  # pragma: no cover - transient while R1 engine is being written
    __all__ = []
