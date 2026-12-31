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


def test_model_is_a_common_option() -> None:
    parser = bench.build_parser()
    assert parser.parse_args(["recordings"]).model == "asr"
    assert parser.parse_args(["--model", "x", "recordings"]).model == "x"
    assert parser.parse_args(["--model", "x", "utterances"]).model == "x"
    assert parser.parse_args(["utterances", "--model", "y"]).model == "y"


def test_out_dir_keeps_default_path() -> None:
    assert bench.out_dir("asr") == bench.STT_DIR
    assert bench.out_dir("parakeet") == bench.STT_DIR / "parakeet"


def test_wer_counts_word_edits() -> None:
    assert bench.wer("Поставь будильник на семь.", "поставь будильник на 8") == 0.25
    assert bench.wer("Поставь будильник на семь.", "поставь будильник на 7") == 0.0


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


def test_p95() -> None:
    assert bench.p95([0.5]) == 0.5
    assert bench.p95([float(n) for n in range(1, 20)]) == 19.0


@pytest.mark.parametrize(
    "forms",
    [
        ["23 марта", "23-го марта", "23го марта", "двадцать третьего марта"],
        ["19:45", "девятнадцать сорок пять"],
        ["в 16:00", "в шестнадцать ноль-ноль"],
        ["на 1,5 процента", "на полтора процента", "на 1,5%"],
        ["с 10-го по 12-е февраля", "с десятого по двенадцатое февраля"],
        ["2027 года", "2027-го года", "две тысячи двадцать седьмого года"],
        ["столик на 4", "столик на четверых"],
        ["минус 8 градусов", "-8 градусов", "минус восемь градусов"],
        ["5 тысяч", "5000", "пять тысяч"],
    ],
)
def test_fold_numbers(forms: list[str]) -> None:
    assert len({bench.fold_numbers(form) for form in forms}) == 1


def test_fold_numbers_keeps_differences() -> None:
    texts = ["12:45", "19:45", "12:40", "двадцать три", "двадцать", "тридцать три"]
    assert len({bench.fold_numbers(text) for text in texts}) == len(texts)
    assert bench.fold_numbers("Двадцать третьего марта") == "20 3 марта"
    assert bench.fold_numbers("5 км, 5м") == "5 км 5м"


@pytest.mark.parametrize(
    "text", ["полтора", "полторы", "полутора", "один с половиной", "1,5"]
)
def test_fold_numbers_half_is_one_word(text: str) -> None:
    assert bench.fold_numbers(f"на {text} процента") == "на 1,5 процента"
    assert bench.fold_numbers("21,5 градуса") == "20 1,5 градуса"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1.5", "1,5"),
        ("на 1.5%.", "на 1,5 процента"),
        ("7.30", "7 30"),
        ("12.45", "12 40 5"),
        ("16.00", "16 0 0"),
        ("в 16.00.", "в 16 0 0"),
        ("16:00", "16 0 0"),
        ("шестнадцать ноль-ноль", "16 0 0"),
        ("16-00", "16 0 0"),
        ("в 16 00.", "в 16 0 0"),
        ("шестнадцать 00", "16 0 0"),
        ("двадцать три 00", "20 3 0 0"),
        ("16.00%", "16 0 процентов"),
        ("10-12", "10 12"),
        ("12-00-34", "12 0 30 4"),
        ("2026-12-00", "2 1000 20 6 12 0"),
        ("5 000", "5 1000"),
        ("8 16 00", "8 16 0"),
        ("16 00 25", "16 0 20 5"),
        ("86 00", "80 6 0"),
        ("16.00.2026", "16 0 2 1000 20 6"),
        ("23.3.2026", "20 3 3 2 1000 20 6"),
        ("версия 1.2.3", "версия 1 2 3"),
        ("v1.5", "v1 5"),
    ],
)
def test_fold_numbers_time_and_decimal(text: str, expected: str) -> None:
    assert bench.fold_numbers(text) == expected


def test_corpus_phrase_10() -> None:
    phrases = {phrase.id: phrase for phrase in bench.load_corpus()}
    assert len(phrases) == 25
    phrase = phrases["10"]
    assert phrase.text == "Поезд в Казань отправляется в двенадцать сорок пять."
    for text in (phrase.text, "Поезд в Казань отправляется в 12:45."):
        assert all(bench.key_found(forms, text) for forms in phrase.keys)
    assert not bench.key_found(phrase.keys[1], "Поезд отправляется в 19:45.")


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


def test_noise_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake(base_url: str, path: Path, vad: object, model: str) -> object:
        text = "Yeah." if path.stem == "hum" else ""
        return bench.Result(3.0, 0.1, text, "", 0)

    monkeypatch.setattr(bench, "run_both", fake)
    monkeypatch.setattr(bench, "load_vad", lambda: None)
    monkeypatch.setattr(bench, "STT_DIR", tmp_path / "stt")
    args = bench.build_parser().parse_args(["--model", "x", "noise"])
    assert bench.asyncio.run(bench.cmd_noise(args)) == 0
    with (tmp_path / "stt" / "x" / "noise.tsv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    assert [row["id"] for row in rows if row["nonempty_batch"] == "1"] == ["hum"]
    assert len(rows) == 5
    assert (tmp_path / "stt" / "synthetic" / "hum.wav").is_file()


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
