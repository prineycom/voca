import importlib.util
import sys
from pathlib import Path
from types import ModuleType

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
