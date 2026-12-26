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
