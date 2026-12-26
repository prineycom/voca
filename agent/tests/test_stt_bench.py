import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

BENCH = Path(__file__).resolve().parents[2] / "bench"


def load() -> ModuleType:
    sys.path.insert(0, str(BENCH))
    path = BENCH / "stt_ru.py"
    spec = importlib.util.spec_from_file_location("stt_ru", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["stt_ru"] = module
    spec.loader.exec_module(module)
    return module


bench = load()


def test_out_dir_keeps_default_path() -> None:
    assert bench.out_dir("asr") == bench.STT_DIR
    assert bench.out_dir("parakeet") == bench.STT_DIR / "parakeet"


def test_wer_counts_word_edits() -> None:
    assert bench.wer("Поставь будильник на семь.", "поставь будильник на 7") == 0.25


def test_cer_ignores_punctuation_and_yo() -> None:
    assert bench.cer("Всё готово?", "все готово") == 0.0


def test_empty_reference() -> None:
    assert bench.wer("", "") == 0.0
    assert bench.cer("", "") == 0.0
    assert bench.wer("", "ага") == 1.0
    assert bench.cer("", "ага") == 1.0


def test_has_question_and_latin() -> None:
    assert bench.has_latin("Yeah.")
    assert not bench.has_question("Yeah.")
    assert bench.has_question("Готово?")
    assert not bench.has_latin("Готово?")


def test_guide_corpora_load() -> None:
    intonation = bench.load_guide_corpus(bench.CORPUS_INTONATION)
    noise = bench.load_guide_corpus(bench.CORPUS_NOISE)
    kinds = [item.kind for item in intonation]
    assert len(intonation) == 41
    assert kinds.count("statement") == 18
    assert kinds.count("intonation") == 18
    assert kinds.count("wh") == 5
    assert len(noise) == 15
    for items in (intonation, noise):
        assert len({item.id for item in items}) == len(items)
        assert all(item.kind in bench.HINTS for item in items)
    texts = {item.id: item.text for item in intonation}
    for n in range(1, 19):
        statement = texts[f"{n:02d}s"]
        question = texts[f"{n:02d}q"]
        assert bench.normalize(statement) == bench.normalize(question)
        assert bench.has_question(question)
        assert not bench.has_question(statement)
    assert set(bench.SETS) == {"intonation", "noise"}


def test_first_missing_resumes(tmp_path: Path) -> None:
    items = bench.load_guide_corpus(bench.CORPUS_INTONATION)
    assert bench.first_missing(items, tmp_path) == 0
    for item in items[:2]:
        (tmp_path / f"{item.id}.wav").write_bytes(b"x")
    assert bench.first_missing(items, tmp_path) == 2
    for item in items:
        (tmp_path / f"{item.id}.wav").write_bytes(b"x")
    assert bench.first_missing(items, tmp_path) == len(items)


def test_write_sha256_matches_sha256sum_format(tmp_path: Path) -> None:
    (tmp_path / "b.wav").write_bytes(b"second")
    (tmp_path / "a.wav").write_bytes(b"first")
    (tmp_path / "notes.txt").write_text("skip")
    path = bench.write_sha256(tmp_path)
    assert path == tmp_path / "recordings.sha256"
    expected = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in [("a.wav", b"first"), ("b.wav", b"second")]
    )
    assert path.read_text() == expected


def test_question_summary() -> None:
    rows = [
        ["01s", "statement", "Сервер упал.", "Сервер упал?", "Сервер упал."],
        ["01q", "intonation", "Сервер упал?", "Сервер упал.", "Сервер упал?"],
        ["c1", "wh", "Почему упала сборка?", "Почему упала сборка?", ""],
    ]
    assert bench.question_summary(rows) == {
        "statement_batch": (1, 1),
        "statement_adapter": (0, 1),
        "intonation_batch": (0, 1),
        "intonation_adapter": (1, 1),
        "wh_batch": (1, 1),
        "wh_adapter": (0, 1),
    }


def test_synthetic_noise_is_repeatable() -> None:
    first = bench.synthetic_noise()
    second = bench.synthetic_noise()
    assert list(first) == ["silence", "white", "brown", "hum", "clicks"]
    for name, frame in first.items():
        assert frame.sample_rate == 16000
        assert frame.num_channels == 1
        assert frame.samples_per_channel == 48000
        assert bytes(frame.data) == bytes(second[name].data)
    assert bench.peak(first["silence"]) == 0
    assert bench.peak(first["clicks"]) > bench.peak(first["white"]) > 0


def test_noise_summary_rules() -> None:
    assert bench.noise_error("noise", "Yeah.")
    assert bench.noise_error("noise", "ага")
    assert not bench.noise_error("noise", "")
    assert bench.noise_error("backchannel", "Mm-hmm.")
    assert not bench.noise_error("backchannel", "Угу.")
    assert not bench.noise_error("background", "Hello there.")


def test_guide_item_drops_interrupted_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "01s.wav"

    def interrupted(target: Path, device: str | None) -> None:
        target.write_bytes(b"cut")
        raise KeyboardInterrupt

    monkeypatch.setattr(bench, "read_answer", lambda prompt: "")
    monkeypatch.setattr(bench, "record_one", interrupted)
    with pytest.raises(KeyboardInterrupt):
        bench.guide_item(path, None)
    assert not path.exists()


def test_record_one_stops_recorder_on_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    class FakeProcess:
        def __init__(self, command: list[str]) -> None:
            calls.append("start")

        def send_signal(self, number: int) -> None:
            calls.append(f"signal {number}")

        def wait(self) -> int:
            calls.append("wait")
            return 0

    def eof(prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr(bench.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(bench, "read_line", eof)
    with pytest.raises(EOFError):
        bench.record_one(tmp_path / "01s.wav", None)
    assert calls == ["start", f"signal {bench.signal.SIGINT}", "wait"]
