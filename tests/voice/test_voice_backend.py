"""Modules 3, 4, 6: speech recognition, intent interpretation and the voice routes (fakes; no models needed)."""

import io
import os
import sys
import types
import wave

import numpy as np
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from api.security import enforce_allowed_origin  # noqa: E402
from voice import routes  # noqa: E402
from voice.catalog import ActionCatalog  # noqa: E402
from voice.interpret import Interpreter, extract_args  # noqa: E402
from voice import piper_speaker  # noqa: E402
from voice.piper_speaker import PiperSpeaker, PiperVoiceMissingError  # noqa: E402
from voice.schemas import InterpretRequest, VoiceContext  # noqa: E402
from voice.stt import MAX_BYTES, AudioError, Recognizer, decode_wav  # noqa: E402


@pytest.mark.parametrize("action,text,expected", [
    ("filter_saved_items", "filter saved items by calculus", {"query": "calculus"}),
    ("filter_saved_items", "search my library for physics", {"query": "physics"}),
    ("filter_saved_items", "find algebra in saved explanations", {"query": "algebra"}),
    ("filter_saved_items", "show saved items matching biology", {"query": "biology"}),
    ("set_saved_view", "show recent explanations", {"view": "recent"}),
    ("set_saved_view", "switch to saved lectures", {"view": "lectures"}),
    ("open_note_explanation", "open explanation one attached to note two", {"index": 2, "explanation": 1}),
    ("open_note_explanation", "play nearby explanation two for voice note one", {"index": 1, "explanation": 2}),
    ("open_note_explanation", "open the first explanation for recording three", {"index": 3, "explanation": 1}),
    ("open_note", "open voice note two at its time", {"index": 2}),
])
def test_personal_storage_voice_arguments(action, text, expected):
    assert extract_args(action, text, ActionCatalog.load()) == expected


def test_default_intent_model_uses_local_cache_without_network(monkeypatch):
    captured = {}

    class FakeSentenceTransformer:
        def __init__(self, model, **kwargs):
            captured.update(model=model, **kwargs)

        def encode(self, items, **kwargs):
            return np.ones((len(items), 2), dtype=np.float32)

    monkeypatch.setenv("SYNAPSE_LOCAL_MODELS_ONLY", "1")
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer),
    )

    Interpreter()._encode(["pause"])

    assert captured["device"] == "cpu"
    assert captured["local_files_only"] is True


def test_background_warmup_initializes_intent_before_stt(monkeypatch):
    calls = []

    class FakeModel:
        def __init__(self, name):
            self.name = name

        def warm(self):
            calls.append(self.name)

    monkeypatch.setattr(routes, "get_interpreter", lambda: FakeModel("intent"))
    monkeypatch.setattr(routes, "get_recognizer", lambda: FakeModel("stt"))

    assert routes.warm_up()
    assert calls == ["intent", "stt"]


def test_http_warmup_initializes_intent_before_stt():
    calls = []

    class FakeModel:
        def __init__(self, name):
            self.name = name

        def warm(self):
            calls.append(self.name)

    routes.warmup(FakeModel("stt"), FakeModel("intent"))
    assert calls == ["intent", "stt"]

CATALOG = ActionCatalog.load()


def wav_bytes(samples, rate=16000, channels=1, width=2):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels), w.setsampwidth(width), w.setframerate(rate)
        w.writeframes((np.asarray(samples) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


TONE = np.sin(np.linspace(0, 400, 16000)) * 0.4


class FakeModel:
    def __init__(self, segments, language="en"):
        self.segments, self.language, self.calls = segments, language, 0

    def transcribe(self, samples, **kwargs):
        self.calls += 1
        info = type("Info", (), {"language": self.language, "language_probability": 0.97})()
        return iter(self.segments), info


def seg(text, p=0.1):
    return type("Seg", (), {"text": f" {text} ", "no_speech_prob": p})()


# ── Speech recognition ───────────────────────────────────────────────────────

def test_decode_rejects_bad_audio():
    with pytest.raises(AudioError):
        decode_wav(b"not a wav")
    with pytest.raises(AudioError):
        decode_wav(wav_bytes(TONE, rate=8000))
    with pytest.raises(AudioError):
        decode_wav(b"x" * (MAX_BYTES + 1))
    with pytest.raises(AudioError):
        decode_wav(wav_bytes(np.zeros(16000 * 31)))


def test_silence_never_reaches_the_model():
    model = FakeModel([seg("Thank you.")])
    rec = Recognizer(loader=lambda: model)
    out = rec.transcribe(wav_bytes(np.zeros(16000)))
    assert out.no_speech and out.text == "" and model.calls == 0 and not rec.loaded


def test_transcribes_and_drops_non_speech_segments():
    rec = Recognizer(loader=lambda: FakeModel([seg("open my bookmarks"), seg("Thank you.", p=0.9)]))
    out = rec.transcribe(wav_bytes(TONE))
    assert out.text == "open my bookmarks" and out.language == "en" and not out.no_speech


def test_model_loads_lazily_once_and_unloads_when_idle():
    now = [0.0]
    loads = []
    rec = Recognizer(loader=lambda: loads.append(1) or FakeModel([seg("hello")]), clock=lambda: now[0])
    rec.transcribe(wav_bytes(TONE))
    rec.transcribe(wav_bytes(TONE))
    assert len(loads) == 1 and rec.loaded
    now[0] = 10_000
    assert rec.unload_if_idle() and not rec.loaded


def test_bad_language_code_is_rejected():
    with pytest.raises(AudioError):
        Recognizer(loader=lambda: FakeModel([])).transcribe(wav_bytes(TONE), "english!")


# ── Interpretation ───────────────────────────────────────────────────────────

class FakeEmbedder:
    """Maps each action's examples to one axis, and a test sentence to the axis named by 'axis:<action>'."""

    def __init__(self, sentence_axis=None):
        self.axes = {a: i for i, a in enumerate(CATALOG.ids())}
        self.lookup = {s: a for lang in CATALOG.languages for a, items in CATALOG.examples(lang).items() for s in items}
        self.sentence_axis = sentence_axis or {}

    def __call__(self, texts):
        out = np.zeros((len(texts), len(self.axes)), dtype=np.float32)
        for i, t in enumerate(texts):
            action = self.lookup.get(t) or self.sentence_axis.get(t)
            if action:
                out[i, self.axes[action]] = 1.0
            else:
                out[i, :] = 0.01
        return out


def ask(text, action=None, **ctx):
    interp = Interpreter(CATALOG, embedder=FakeEmbedder({text: action} if action else {}))
    ctx.setdefault("screen", "explanation")
    ctx.setdefault("video_id", "aircAruvnKk")
    return interp.interpret(InterpretRequest(text=text, context=VoiceContext(**ctx)))


def test_clear_match_executes_with_arguments():
    res = ask("skip ahead a minute please", "seek_lecture")
    assert (res.decision, res.action, res.args) == ("execute", "seek_lecture", {"direction": "forward", "seconds": 60})


def test_unrelated_sentence_is_refused_not_guessed():
    res = ask("blah blah")
    assert res.decision == "unsupported" and res.action is None


def test_risky_action_always_asks_first():
    res = ask("delete the second one", "remove_item", screen="bookmarks", video_id=None)
    assert (res.decision, res.action, res.args) == ("confirm", "remove_item", {"index": 2})


def test_missing_required_value_is_reported_not_run():
    res = ask("open it", "open_item", screen="bookmarks", video_id=None)
    assert res.decision == "unsupported" and res.message_key == "missing_index"


def test_question_is_routed_to_qa():
    res = ask("why is the curve flat", "ask_question")
    assert (res.decision, res.action, res.args) == ("ask_question", "ask_question", {"question": "why is the curve flat"})


def test_practice_word_opens_practice_not_the_timeline():
    # The real embedding put "I want to practise this lecture" on open_timeline (0.85 vs 0.72).
    res = ask("I really want to practise this whole lecture", "open_timeline")
    assert (res.decision, res.action) == ("execute", "start_practice")


LIBRARY = dict(screen="library", video_id=None,
               available_actions=["open_item", "play_item_audio", "read_saved_item", "navigate_home"])


def ask_close(text, scores, **ctx):
    """Interpret with fixed similarity scores, to reproduce a close call the real embedding makes."""
    interp = Interpreter(CATALOG, embedder=FakeEmbedder())
    interp.scores = lambda _text: {a: 0.0 for a in CATALOG.ids()} | scores
    return interp.interpret(InterpretRequest(text=text, context=VoiceContext(**ctx)))


def test_library_open_without_audio_words_opens_the_explanation():
    # "open explanation one" sat between play_item_audio (0.67) and open_item (0.63) with the real embedding.
    res = ask_close("open explanation one", {"play_item_audio": 0.67, "open_item": 0.63}, **LIBRARY)
    assert (res.decision, res.action, res.args) == ("execute", "open_item", {"index": 1})


def test_library_audio_words_still_play():
    res = ask_close("I want to listen to item two", {"open_item": 0.70, "play_item_audio": 0.66}, **LIBRARY)
    assert (res.decision, res.action, res.args) == ("execute", "play_item_audio", {"index": 2})


LECTURE = dict(screen="explanation", video_id="aircAruvnKk",
               available_actions=["toggle_voice_note", "navigate_notes", "navigate_home", "play_lecture"])


def test_open_my_notes_on_the_lecture_opens_the_notes_screen_not_a_recording():
    # The real embedding sent "open my wise notes" (a mishearing) to toggle_voice_note at 0.74.
    res = ask_close("open my wise notes", {"toggle_voice_note": 0.74, "navigate_notes": 0.55}, **LECTURE)
    assert (res.decision, res.action) == ("execute", "navigate_notes")


def test_recording_words_still_record_a_note():
    res = ask_close("start my note", {"toggle_voice_note": 0.75, "navigate_notes": 0.66}, **LECTURE)
    assert res.action == "toggle_voice_note"
    res = ask_close("open a note and record it", {"toggle_voice_note": 0.75, "navigate_notes": 0.66}, **LECTURE)
    assert res.action == "toggle_voice_note"


HOME = dict(screen="home", available_actions=["search_lectures", "read_list", "navigate_bookmarks", "continue_lecture"])


def test_search_verb_runs_the_search_instead_of_asking():
    # The real embedding gave "search synapse lecture" 0.61 (confirm) and "search for ..." a tie with read_list.
    res = ask_close("search synapse lecture", {"search_lectures": 0.61, "read_list": 0.40}, **HOME)
    assert (res.decision, res.action, res.args) == ("execute", "search_lectures", {"query": "synapse"})
    res = ask_close("search for synapse lecture", {"search_lectures": 0.61, "read_list": 0.58}, **HOME)
    assert (res.decision, res.action, res.args) == ("execute", "search_lectures", {"query": "synapse"})


def test_search_verb_does_not_override_a_better_navigation_match():
    res = ask_close("find my bookmarks", {"navigate_bookmarks": 0.90, "search_lectures": 0.60}, **HOME)
    assert res.action == "navigate_bookmarks"


def test_a_topic_that_is_only_the_word_lecture_is_kept():
    res = ask_close("search lectures", {"search_lectures": 0.61}, **HOME)
    assert res.args == {"query": "lectures"}


def test_library_clear_winner_is_not_overridden():
    res = ask_close("play number four", {"play_item_audio": 0.95, "open_item": 0.60}, **LIBRARY)
    assert res.action == "play_item_audio"


def test_library_explanation_screen_without_a_number_asks_which_one():
    res = ask("go to the explanation screen", **LIBRARY)
    assert (res.decision, res.message_key) == ("unsupported", "missing_index")


def test_practice_word_leaves_timeline_questions_and_other_screens_alone():
    assert ask("show the practice moments on the timeline", "open_timeline").action == "open_timeline"
    assert ask("why do doctors practise for years", "ask_question").action == "ask_question"
    assert ask("practise this whole lecture", "open_timeline",
               available_actions=["open_timeline", "play_lecture"]).action == "open_timeline"


def test_questions_are_recognised_on_any_screen():
    assert ask("why is it flat", "ask_question", video_id=None).decision == "ask_question"


def test_how_do_i_question_is_answered_from_the_catalog():
    res = ask("how do I bookmark this", "app_question", screen="home")
    assert (res.decision, res.action) == ("execute", "app_question")


def test_actions_not_on_this_screen_are_never_chosen():
    assert ask("play the video", "play_lecture", screen="library", video_id=None).decision == "unsupported"


def test_what_is_playing_decides_between_lecture_and_explanation():
    assert ask("pause", "pause_explanation", playing="lecture").decision == "unsupported"
    assert ask("pause", "pause_explanation", playing="explanation").action == "pause_explanation"


@pytest.mark.parametrize("playing", ["lecture", "none", "unknown"])
def test_the_verb_decides_play_or_pause_whatever_is_playing(playing):
    # Removing the opposite verb by state turned play and pause into a toggle.
    play = ask_close("play the video", {"play_lecture": 0.80, "pause_lecture": 0.82}, screen="explanation", playing=playing)
    pause = ask_close("pause the video", {"play_lecture": 0.82, "pause_lecture": 0.80}, screen="explanation", playing=playing)
    assert (play.decision, play.action) == ("execute", "play_lecture")
    assert (pause.decision, pause.action) == ("execute", "pause_lecture")


def test_a_content_question_goes_to_the_lecture_not_to_a_command_sharing_its_words():
    # "why does the voltage increase" scored 0.47 for "make the lecture louder" with the real embedding.
    res = ask_close("why does the voltage increase", {"change_lecture_volume": 0.47, "ask_question": 0.2},
                    screen="explanation", video_id="aircAruvnKk")
    assert (res.decision, res.action, res.args) == ("ask_question", "ask_question", {"question": "why does the voltage increase"})


def test_a_close_command_still_wins_over_the_question_shape():
    res = ask_close("can you pause the video", {"pause_lecture": 0.95, "ask_question": 0.3},
                    screen="explanation", video_id="aircAruvnKk", playing="lecture")
    assert (res.decision, res.action) == ("execute", "pause_lecture")


def test_yes_only_counts_while_a_confirmation_is_pending():
    assert ask("yes", "confirm_yes").decision == "unsupported"
    assert ask("yes", "confirm_yes", pending_confirmation="remove_item").action == "confirm_yes"


@pytest.mark.parametrize("action,text,expected", [
    ("open_item", "open the second one", {"index": 2}),
    ("open_item", "number 12", {"index": 12}),
    ("seek_lecture", "go back thirty five seconds", {"direction": "backward", "seconds": 35}),
    ("seek_lecture", "rewind two minutes", {"direction": "backward", "seconds": 120}),
    ("change_text_size", "the letters are too big, make them smaller", {"change": "smaller"}),
    ("change_listening_speed", "the voice is too quick, slow it down", {"direction": "slower"}),
    ("set_theme", "turn on dark mode", {"theme": "night"}),
    ("search_lectures", "find lectures on quantum mechanics", {"query": "quantum mechanics"}),
    ("explore_subject", "open the biology lectures", {"subject": "Biology"}),
    ("set_presentation_mode", "hide the video", {"mode": "accessibility"}),
])
def test_argument_values(action, text, expected):
    assert extract_args(action, text, CATALOG) == expected


# ── Routes ───────────────────────────────────────────────────────────────────

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "SPEECH_CACHE_DIR", str(tmp_path / "voice-cache"))
    app = FastAPI()
    # Mounted the way api/main.py mounts it, including the browser-origin check.
    app.include_router(routes.router, dependencies=[Depends(enforce_allowed_origin)])
    rec = Recognizer(loader=lambda: FakeModel([seg("open my bookmarks")]))
    interp = Interpreter(CATALOG, embedder=FakeEmbedder({"open my bookmarks": "navigate_bookmarks"}))
    spoken = []

    class Tts:
        def generate(self, text, path):
            spoken.append(text)
            open(path, "wb").write(b"ID3fake")

    app.dependency_overrides[routes.get_recognizer] = lambda: rec
    app.dependency_overrides[routes.get_interpreter] = lambda: interp
    app.dependency_overrides[routes.get_tts] = lambda: Tts()
    c = TestClient(app)
    c.spoken = spoken
    return c


def test_transcribe_route(client):
    r = client.post("/voice/transcribe", files={"file": ("a.wav", wav_bytes(TONE), "audio/wav")})
    assert r.status_code == 200 and r.json()["text"] == "open my bookmarks"
    assert client.post("/voice/transcribe", files={"file": ("a.wav", b"junk", "audio/wav")}).status_code == 422
    big = client.post("/voice/transcribe", files={"file": ("a.wav", b"x" * (MAX_BYTES + 10), "audio/wav")})
    assert big.status_code == 413


def test_interpret_route(client):
    body = {"text": "open my bookmarks", "context": {"screen": "home"}}
    r = client.post("/voice/interpret", json=body)
    assert r.status_code == 200 and r.json()["action"] == "navigate_bookmarks" and r.json()["decision"] == "execute"
    body["context"]["available_actions"] = ["fly_away"]
    assert client.post("/voice/interpret", json=body).status_code == 422
    assert client.post("/voice/interpret", json={"text": "", "context": {"screen": "home"}}).status_code == 422


def test_speak_route_caches_repeated_phrases(client):
    first = client.post("/voice/speak", json={"text": "Opening your bookmarks."})
    again = client.post("/voice/speak", json={"text": "Opening   your bookmarks."})
    assert first.status_code == again.status_code == 200 and first.headers["content-type"] == "audio/wav"
    assert client.spoken.count("Opening your bookmarks.") <= 1
    assert client.post("/voice/speak", json={"text": "x" * 401}).status_code == 422


def test_speech_cache_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "SPEECH_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(routes, "SPEECH_CACHE_MAX_FILES", 2)
    for index, text in enumerate(("one", "two", "three")):
        path = tmp_path / (routes.hashlib.sha256(text.encode()).hexdigest() + ".wav")
        path.write_bytes(b"RIFF")
        os.utime(path, (index + 1, index + 1))
    routes._prune_speech_cache(now=3)
    assert len(list(tmp_path.glob("*.wav"))) == 2


def test_old_edge_mp3_replies_are_pruned(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "SPEECH_CACHE_DIR", str(tmp_path))
    stale = tmp_path / (routes.hashlib.sha256(b"old").hexdigest() + ".mp3")
    stale.write_bytes(b"ID3")
    routes._prune_speech_cache()
    assert not stale.exists()


def test_speech_cache_key_includes_voice_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "SPEECH_CACHE_DIR", str(tmp_path))
    slow = PiperSpeaker(voice="v", voice_dir=tmp_path, length_scale=1.2)
    fast = PiperSpeaker(voice="v", voice_dir=tmp_path, length_scale=1.0)
    other = PiperSpeaker(voice="w", voice_dir=tmp_path, length_scale=1.2)
    paths = {routes._speech_cache_path(s, "Okay.") for s in (slow, fast, other)}
    assert len(paths) == 3 and all(p.endswith(".wav") for p in paths)
    assert routes._speech_cache_path(slow, "Okay.") == routes._speech_cache_path(
        PiperSpeaker(voice="v", voice_dir=tmp_path, length_scale=1.2), "Okay.")


def test_piper_settings_are_validated(monkeypatch, tmp_path):
    monkeypatch.setenv("SYNAPSE_PIPER_VOICE", "en_GB-test-low")
    monkeypatch.setenv("SYNAPSE_PIPER_VOICE_DIR", str(tmp_path))
    monkeypatch.setenv("SYNAPSE_PIPER_LENGTH_SCALE", "9")
    monkeypatch.setenv("SYNAPSE_PIPER_SPEAKER", "not-a-number")
    speaker = PiperSpeaker()
    assert speaker.model_path == tmp_path / "en_GB-test-low.onnx"
    assert speaker.length_scale == 2.0 and speaker.speaker_id is None
    monkeypatch.setenv("SYNAPSE_PIPER_LENGTH_SCALE", "slow")
    assert PiperSpeaker().length_scale == piper_speaker.DEFAULT_LENGTH_SCALE


def test_missing_piper_voice_is_a_clear_error(tmp_path):
    speaker = PiperSpeaker(voice="absent-voice", voice_dir=tmp_path)
    with pytest.raises(PiperVoiceMissingError, match="python -m voice.piper_speaker download"):
        speaker.generate("Hello.", str(tmp_path / "out.wav"))


def test_speak_route_reports_missing_voice_as_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "SPEECH_CACHE_DIR", str(tmp_path / "voice-cache"))
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_tts] = lambda: PiperSpeaker(voice="absent-voice", voice_dir=tmp_path)
    response = TestClient(app).post("/voice/speak", json={"text": "Hello."})
    assert response.status_code == 503 and response.json()["detail"] == "Speech is not available right now."
    assert not list((tmp_path / "voice-cache").glob("*.wav"))


def test_installed_piper_voice_speaks(tmp_path):
    pytest.importorskip("piper")
    speaker = PiperSpeaker()
    if not speaker.model_path.is_file():
        pytest.skip(f"Piper voice not installed at {speaker.model_path}")
    out = tmp_path / "reply.wav"
    speaker.generate("Okay, opening your bookmarks.", str(out))
    with wave.open(str(out), "rb") as wav:
        assert wav.getnframes() / wav.getframerate() > 0.5


def test_foreign_browser_origin_is_refused(client):
    r = client.post("/voice/interpret", json={"text": "hi", "context": {"screen": "home"}}, headers={"Origin": "http://evil.example"})
    assert r.status_code == 403


def test_excess_voice_work_is_rejected_without_queueing(client):
    assert routes._voice_turn_gate.acquire(blocking=False)
    try:
        response = client.post(
            "/voice/interpret",
            json={"text": "hi", "context": {"screen": "home"}},
        )
    finally:
        routes._voice_turn_gate.release()
    assert response.status_code == 429


def test_excess_speech_work_is_rejected_without_queueing(client):
    assert routes._speech_gate.acquire(blocking=False)
    try:
        response = client.post("/voice/speak", json={"text": "Hello."})
    finally:
        routes._speech_gate.release()
    assert response.status_code == 429


@pytest.mark.parametrize("text,expected", [
    ("my username is m a h a 2 2", "maha22"),
    ("the username is s m i t h", "smith"),
    ("username learner underscore one", "learner_1"),
    ("type my username, it is alex k", "alexk"),
    ("set my user name to student one", "student1"),
    ("my username is maha dot k", "maha.k"),
    ("it is maha khalid", "mahakhalid"),
])
def test_username_is_taken_from_speech_or_spelling(text, expected):
    assert extract_args("fill_username", text, ActionCatalog.load()) == {"name": expected}


@pytest.mark.parametrize("text", ["my username is x", "my username is", "username underscore a b"])
def test_an_impossible_username_is_asked_for_again_not_typed(text):
    # Too short, empty, or starting with a symbol: the account rule would refuse it, so nothing is filled in.
    assert extract_args("fill_username", text, ActionCatalog.load()) == {}


@pytest.mark.parametrize("text,expected", [
    ("start an assessment with ten questions", {"mode": "assessment", "count": 10}),
    ("give me eight practice questions", {"mode": "practice", "count": 8}),
    ("make a test of three questions", {"mode": "assessment", "count": 5}),  # below the minimum: the minimum
    ("give me twenty practice questions", {"mode": "practice", "count": 10}),  # above the maximum: the maximum
    ("start the practice questions", {"mode": "practice"}),
])
def test_quiz_mode_and_count_are_heard(text, expected):
    catalog = ActionCatalog.load()
    args = extract_args("quiz_start", text, catalog)
    assert args == expected
    assert catalog.validate_args("quiz_start", args) == expected


def test_welcome_and_account_screens_are_voice_screens():
    catalog = ActionCatalog.load()
    for screen in ("welcome", "login", "signup"):
        VoiceContext(screen=screen)  # accepted by the request schema
    assert {"set_presentation_mode", "get_started", "skip_onboarding"} <= {a.id for a in catalog.for_screen("welcome")}
    assert {"fill_username", "open_signup"} <= {a.id for a in catalog.for_screen("login")}
    assert {"fill_username", "open_login"} <= {a.id for a in catalog.for_screen("signup")}
    # Passwords are never a voice action.
    assert not [a.id for a in catalog.for_screen("login") if "password" in a.id or "password" in a.params]


def test_quiz_answer_letters_and_numbers():
    from voice.catalog import ActionCatalog
    from voice.interpret import extract_args
    cat = ActionCatalog.load()
    for text, want in [("option two", 2), ("answer B", 2), ("I choose answer c", 3), ("pick the first one", 1), ("go with option 4", 4)]:
        assert extract_args("quiz_answer", text, cat) == {"index": want}, text
    assert extract_args("quiz_answer", "I have a question", cat) == {}
