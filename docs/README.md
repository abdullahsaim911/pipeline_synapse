# Synapse Documentation Index

Synapse makes STEM lecture videos accessible to blind and low-vision students.
It finds the moments where a lecture depends on something visual ("look at
this graph"), describes what is on screen, and speaks an explanation, with
voice control, Ask a Question, practice quizzes and a personal library.

## User guides

- **[Screen Reader and Voice Control User Guide — English](synapse-screen-reader-and-voice-guide-en.md)** - NVDA, keyboard and voice workflows for lectures, explanations, notes, Library and quizzes.
- **[स्क्रीन रीडर और वॉयस कंट्रोल की हिंदी यूज़र गाइड](synapse-screen-reader-and-voice-guide-hi.md)** - NVDA, keyboard shortcuts, voice commands, lectures, explanations, notes, Library और quiz चलाने के चरण।
- **[Web manual test guide](synapse-web-manual-test-guide.md)** and **[voice command reference](synapse-web-voice-reference.md)**

## Developer starting points

- **[API README](../api/README.md)** - how to run the backend, code layout, every endpoint, rules for changes and how to run the tests. Start here.
- **[Complete Pipeline Documentation](SYNAPSE_COMPLETE_PIPELINE_DOCUMENTATION.md)** and **[pipeline overview](pipeline-overview.md)** - problem statement and the original pipeline design.
- **[App startup and model readiness](app-startup-and-model-readiness.md)**, **[TTS streaming](tts-streaming.md)**, **[database foundation and ERD](database-foundation-and-final-erd.md)**
- **[Archive](archive/)** - removed prompt versions kept for reference (each file names the commit it came from).

## How the system fits together

```
YouTube URL
  -> processing job (api/processing_jobs.py)
       frame_extraction  +  transcription (own worker process)
       -> synchronizer: intervention points  -> saved to the database
  -> explanation preparation (api/explanation_preparation.py), per point:
       1. VLM evidence   vlm_engine + vlm_interface  (Qwen3-VL-8B on Modal)
       2. text           synthesizer  (Ollama mistral, Modal Ministral-3-14B, or Gemini)
       3. speech         tts_engine   (Pocket TTS, Kokoro fallback), streamed to the app
Learner features: qa/ (Ask, Gemini), quiz/ (practice questions, Gemini),
voice/ (spoken commands, own worker process; Piper replies), personal library,
voice notes and history under /me.
```

## Module documentation

These detailed module write-ups describe the pipeline as first designed. Where
they differ from the code, the code and the API README are current. Notable
changes since they were written: the VLM is now a Modal-hosted Qwen3-VL model
(not local Qwen2-VL), explanation speech uses Pocket TTS with Kokoro (not
Edge-TTS/SpeechT5), and visual content is classified into 12 canonical
categories.

1. **[Frame Extraction (M0)](modules/01_frame_extraction_module.md)** - pedagogically important keyframes (CLIP classification, complexity scoring, semantic de-duplication)
2. **[Transcription (M0b)](modules/02_transcription_module.md)** - timed transcript: YouTube captions, faster-whisper fallback
3. **[Synchronizer (M1)](modules/03_synchronizer_module.md)** - detects moments where visual access is lost (deictic speech, silent drawing, complexity)
4. **[VLM Interface (M5a)](modules/04_vlm_interface_module.md)** - transport to the vision-language model
5. **[VLM Engine (M2)](modules/05_vlm_engine_module.md)** - single-frame structured observation; prompt text in `vlm_engine/prompts.py`
6. **[LLM Interface (M5b)](modules/06_llm_interface_module.md)** - text-generation providers and the Ollama client
7. **[Synthesizer (M3)](modules/07_synthesizer_module.md)** - fuses transcript and visual evidence into a spoken explanation (brief / explanatory / detailed)
8. **[TTS Engine (M6)](modules/08_tts_engine_module.md)** - speech generation and streaming
9. **[Orchestrator (M4)](modules/09_orchestrator_module.md)** - runs detection and the per-intervention evidence, text and audio steps

## Key concepts

- **Intervention point** - a moment where the lecture relies on something
  visual and Synapse inserts a description ("suffer point" in older docs).
- **Explanation modes** - brief, explanatory (the default) and detailed.
- **Content categories** - CT-01 charts, CT-02 mathematics, CT-03 science and
  technical structures, CT-04 flows and networks, CT-05 tables, CT-06
  instructional text, CT-07 geometry, CT-08 programming, CT-09 user interfaces,
  CT-10 maps, CT-11 observational images, CT-12 physical scenes.
