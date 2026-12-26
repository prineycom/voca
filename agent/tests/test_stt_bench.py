import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from livekit import rtc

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
stand = sys.modules["audio_stand"]


def saved(root: Path) -> None:
    rows = [
        {
            "session_id": "s1",
            "item_id": "item_a",
            "text": "Слушай привет как дела",
            "segments": [
                {"text": "привет", "seconds": 0.5},
                {"text": "как дела", "seconds": 0.7},
            ],
            "sample_rate": 24000,
            "seconds": 1.2,
        },
        {
            "session_id": "s1",
            "item_id": "item_b",
            "text": "пока",
            "segments": [{"text": "пока", "seconds": 0.3}],
            "sample_rate": 24000,
            "seconds": 0.3,
        },
    ]
    root.mkdir(parents=True)
    (root / "index.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    stand.write_wav(
        root / "s1" / "item_a.wav",
        rtc.AudioFrame(
            data=bytes(480), sample_rate=24000, num_channels=1, samples_per_channel=240
        ),
    )


def fake_recognizer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    models: list[str] = []

    async def fake(
        base_url: str, frame: rtc.AudioFrame, model: str
    ) -> tuple[str, float]:
        models.append(model)
        return "новый", 0.1

    monkeypatch.setattr(bench, "recognize_batch", fake)
    monkeypatch.setattr(bench, "STT_DIR", tmp_path / "stt")
    return models


def test_utterances_parser(tmp_path: Path) -> None:
    args = bench.build_parser().parse_args(
        [
            "--base-url",
            "http://127.0.0.1:9/v1",
            "utterances",
            "--model",
            "parakeet",
            "--path",
            str(tmp_path),
        ]
    )
    assert args.command == "utterances"
    assert args.model == "parakeet"
    assert args.path == tmp_path
    assert args.base_url == "http://127.0.0.1:9/v1"
    default = bench.build_parser().parse_args(["utterances"])
    assert default.model == "asr"
    assert default.path == Path("~/.voca/recordings")


def test_utterances_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "rec"
    saved(root)
    models = fake_recognizer(monkeypatch, tmp_path)
    args = bench.build_parser().parse_args(
        ["utterances", "--model", "parakeet", "--path", str(root)]
    )
    assert bench.asyncio.run(bench.cmd_utterances(args)) == 0
    assert models == ["parakeet"]
    table = tmp_path / "stt" / "utterances" / "parakeet" / "utterances.tsv"
    with table.open(encoding="utf-8") as file:
        lines = list(csv.reader(file, delimiter="\t"))
    assert lines == [
        ["item", "saved", "new", "seconds"],
        ["s1/item_a", "привет как дела", "новый", "1.2"],
    ]


def test_utterances_missing_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_recognizer(monkeypatch, tmp_path)
    args = bench.build_parser().parse_args(["utterances", "--path", str(tmp_path)])
    assert bench.asyncio.run(bench.cmd_utterances(args)) == 1


def test_utterances_skips_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "rec"
    saved(root)
    fake_recognizer(monkeypatch, tmp_path)

    def refuse(url: str) -> None:
        raise SystemExit("health called")

    monkeypatch.setattr(bench, "health", refuse)
    monkeypatch.setattr(
        sys, "argv", ["stt_ru.py", "utterances", "--model", "x/y", "--path", str(root)]
    )
    assert bench.main() == 0
    assert (tmp_path / "stt" / "utterances" / "x_y" / "utterances.tsv").is_file()
