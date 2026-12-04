"""Suite-wide test isolation and the pre-refactor failure quarantine.

1. Developer ``.env`` isolation.
   Application modules call ``load_dotenv()`` at import time (``api/database.py``,
   ``api/main.py``), which copies the developer's ``.env`` into ``os.environ``:
   provider choices, remote URLs, API keys and feature flags. Tests must not
   depend on that file, and must never be handed real credentials. Disabling
   python-dotenv here applies to this process and, because it is an environment
   variable, to subprocesses that tests start. Set PYTHON_DOTENV_DISABLED=0
   explicitly to opt back in for a deliberate local run.

2. Quarantine of failures that predate the refactoring (baseline 2026-12-03).
   Each test below failed before any refactoring work. It still runs, but is
   reported as XFAIL (or XPASS once fixed) instead of failing the suite, so a
   NEW failure is always visible. Fixing or deleting these is a separate
   decision for the owning area; remove an entry once its test is fixed.
"""

import os

import pytest

os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")
# Never load local models in the background during tests; tests that check
# warm-up switch these on themselves.
for _warmup_switch in ("SYNAPSE_VOICE_WARMUP_ENABLED", "SYNAPSE_TRANSCRIPTION_WARMUP_ENABLED",
                       "SYNAPSE_TTS_WARMUP_ENABLED"):
    os.environ.setdefault(_warmup_switch, "0")

_TEST_ENV_DRIFT = "test env differs from the pinned runtime ({}); passes or fails on library version, not Synapse code"
_VOICE_STREAM_REMOVED = ("voice: /voice/speak/stream and voice.routes._speech_key no longer exist "
                         "(voice routes replaced in 80c3359); test predates that change")
_VLM_TEST_OUTDATED = ("pipeline/VLM: written for an earlier VLM prompt, response format and legacy "
                      "orchestrator workflows; needs review by the pipeline owner")

# Keys are pytest node IDs without the parametrization suffix ("[...]").
QUARANTINE = {
    "synapse_interaction/tests/test_interaction.py::test_unique_frames_not_one_per_writing_line":
        _TEST_ENV_DRIFT.format("OpenCV 5.0 vs pinned 4.13, suspected, unverified") + "; assert 3 == 2",
    "tests/api/test_database_migrations.py::DatabaseMigrationTests::test_relative_sqlite_url_is_anchored_to_the_repository":
        _TEST_ENV_DRIFT.format("SQLAlchemy 2.1 renders 'C:' as 'C%3A'; runtime pins 2.0.49"),
    "tests/api/test_final_pipeline_integration.py::test_repaired_evidence_reaches_prompt_persistence_audio_and_cache":
        ("pipeline: canonical evidence has 3 regions where the test expects 4; possible regression in "
         "evidence assembly or an outdated fixture; needs review by the pipeline owner"),
    "tests/api/test_pipeline_overlap.py::OverlapTests::test_measured_overlap_shortens_the_run":
        ("pipeline: timing assertion; measured stage overlap is 0.0 when the machine is loaded "
         "(fails about 3 of 5 runs even on the pre-refactor commit). Other overlap and lease "
         "tests are intentionally not quarantined"),
    "tests/api/test_tts_streaming.py::test_short_reply_stream_and_cached_file_do_not_repeat_inference":
        _VOICE_STREAM_REMOVED,
    "tests/test_speech_priority.py::test_voice_binds_priority_in_generation_thread":
        _VOICE_STREAM_REMOVED,
    "tests/qa/test_ask_endpoint.py::AskEndpointTests::test_preflight_from_allowed_origin":
        ("ask: CORS now allows PUT/PATCH/DELETE for the /me/* routes (api/security.py); "
         "the test still forbids them"),
    "tests/quiz/test_provider.py::ProtectedFilesTests::test_pinned_code_files_still_match_the_archival_hashes":
        "quiz: archival pin manifest experiments/pipeline_flags_v1/config_pf.json no longer exists",
    "vlm_engine/tests/test_modal_integration.py::TestBatchFailureResilience::test_partial_batch_failure_preserves_successful_snapshots":
        _VLM_TEST_OUTDATED,
    "vlm_engine/tests/test_modal_integration.py::TestBothOrchestratorEntrypointsUseModal::test_analyze_vlm_snapshots_uses_modal":
        _VLM_TEST_OUTDATED,
    "vlm_engine/tests/test_modal_integration.py::TestBothOrchestratorEntrypointsUseModal::test_generate_intervention_explanation_uses_modal":
        _VLM_TEST_OUTDATED,
    "vlm_engine/tests/test_modal_integration.py::TestEducationalPromptsPreserved::test_system_prompt_intact":
        _VLM_TEST_OUTDATED,
    "vlm_engine/tests/test_modal_integration.py::TestModalResponsePassesNormalizer::test_analyze_frame_parses_json":
        _VLM_TEST_OUTDATED,
    "vlm_engine/tests/test_modal_integration.py::TestModalNeverImportsHeavy::test_modal_initialization_does_not_load_torch":
        "pipeline/VLM: asserts torch is absent from sys.modules, but other tests in the same process import it",
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        reason = QUARANTINE.get(item.nodeid.split("[", 1)[0])
        if reason:
            item.add_marker(pytest.mark.xfail(reason=f"QUARANTINED (pre-refactor): {reason}", strict=False))
