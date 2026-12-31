import array
import csv
import hashlib
import importlib.util
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from livekit import rtc

BENCH = Path(__file__).resolve().parents[2] / "bench"
NAMES = frozenset({"приней", "priney", "приня"})
Metrics = dict[str, Any]


def load() -> ModuleType:
    sys.path.insert(0, str(BENCH))
    path = BENCH / "stt_compare.py"
    spec = importlib.util.spec_from_file_location("stt_compare", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["stt_compare"] = module
    spec.loader.exec_module(module)
    return module


bench = load()
stand = sys.modules["audio_stand"]
stt_ru = sys.modules["stt_ru"]
NOISE_SUMS = {
    "silence": "55873fecc61a79e8",
    "white": "3189a9f91c9e34ec",
    "brown": "6374ce6d0b9f78ba",
    "hum": "3f3c3a8f65cca203",
    "clicks": "3be575dfc58f7aaa",
}

ROWS = [
    ["history", "s1/a", "Приней, открой окно", "0", "1", "0"],
    ["history", "s1/b", "Спроси у Хермеса * погоду", "1", "0", "1"],
    ["live", "001", "Закрой дверь", "0", "0", "0"],
]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    stt = tmp_path / "stt"
    recordings = tmp_path / "recordings"
    monkeypatch.setattr(bench, "STT_DIR", stt)
    monkeypatch.setattr(bench, "RECORDINGS", recordings)
    monkeypatch.setattr(bench, "changes", lambda: "")
    monkeypatch.setattr(bench, "head", lambda: "c0ffee")
    tone = rtc.AudioFrame(
        data=b"\x00\x10" * 1600,
        sample_rate=16000,
        num_channels=1,
        samples_per_channel=1600,
    )
    index = ""
    for name in ("a", "b"):
        stand.write_wav(recordings / "s1" / f"{name}.wav", tone)
        row = {"session_id": "s1", "item_id": name, "text": "СЕКРЕТ", "segments": []}
        index += json.dumps(row, ensure_ascii=False) + "\n"
    (recordings / "index.jsonl").write_text(index, encoding="utf-8")
    stand.write_wav(stt / "live" / "001.wav", tone)
    for phrase in bench.load_corpus():
        stand.write_wav(stt / f"{phrase.id}.wav", tone)
    for phrase in bench.load_corpus(bench.CORPUS_TERMS):
        stand.write_wav(stt / "terms" / f"{phrase.id}.wav", tone)
    return stt


def write_draft(stt: Path, rows: list[list[str]]) -> None:
    bench.write_tsv(stt / "reference" / "draft.tsv", bench.DRAFT_HEADER, rows)
    bench.write_tsv(
        stt / "reference" / "consensus.tsv", ["set", "item"], [row[:2] for row in ROWS]
    )


def command(*argv: str) -> int:
    args = bench.build_parser().parse_args(argv)
    code = bench.COMMANDS[args.command](args)
    assert isinstance(code, int)
    return code


def run_args(label: str = "tinyasr", run: str = "1") -> list[str]:
    pid_file = bench.STT_DIR / "server.pid"
    pid_file.write_text(str(os.getpid()))
    return [
        "run",
        "--label",
        label,
        "--base-url",
        "http://127.0.0.1:9/v1",
        "--pid-file",
        str(pid_file),
        "--run",
        run,
    ]


def fake_server(
    monkeypatch: pytest.MonkeyPatch, family: str, answer: Callable[[int], str]
) -> list[int]:
    calls: list[int] = []

    async def batch(
        base_url: str, frame: rtc.AudioFrame, model: str
    ) -> tuple[str, float]:
        calls.append(frame.samples_per_channel)
        return answer(len(calls) - 1), 0.1

    async def adapter(
        base_url: str, frame: rtc.AudioFrame, vad: object, model: str
    ) -> tuple[str, int]:
        return "", 0

    monkeypatch.setattr(bench, "recognize_batch", batch)
    monkeypatch.setattr(bench, "recognize_adapter", adapter)
    monkeypatch.setattr(bench, "load_vad", lambda: None)
    monkeypatch.setattr(bench, "family_of", lambda url: family)
    monkeypatch.setattr(bench, "agent_names", lambda: NAMES)
    monkeypatch.setattr(bench, "FALLBACK_FILE", bench.STT_DIR / "01.wav")
    return calls


def expected_answers() -> list[str]:
    phrases = [phrase.text for phrase in bench.load_corpus()]
    terms = [phrase.text for phrase in bench.load_corpus(bench.CORPUS_TERMS)]
    saved = ["Приней, открой окно.", "Спроси у Хермеса про погоду?", "Закрой дверь."]
    return ["разогрев", *phrases, *saved, *terms, *[""] * 5]


def test_align_wildcard() -> None:
    assert bench.align("открой * окно", "открой большое окно") == (0, 0, 2)
    assert bench.align("открой * окно", "открой окно") == (0, 0, 2)
    assert bench.align("открой * окно", "открой очень большое окно") == (1, 0, 2)
    assert bench.align("открой * окно", "закрой это окно") == (1, 0, 2)
    assert bench.align("*", "что угодно") == (1, 0, 0)
    assert bench.align("*", "") == (0, 0, 0)
    assert bench.align("в 5 * 6 часов", "в пять или шесть часов") == (0, 0, 4)


def test_align_folds_numbers() -> None:
    assert bench.align("двадцать третьего марта", "23-го марта") == (0, 0, 3)
    assert bench.align("двадцать третьего марта", "24 марта") == (1, 0, 3)


def test_longest_deletion() -> None:
    assert bench.align("а б в г д", "а д") == (3, 3, 5)
    assert bench.align("а б в г д", "а в д") == (2, 1, 5)
    assert bench.align("а б в г", "") == (4, 4, 4)
    assert bench.align("а б * в г д", "а д") == (3, 3, 5)
    assert bench.align("а б в г", "х") == (4, 3, 4)
    assert bench.align("а б", "а б в г д е") == (4, 0, 2)


def answer(text: str, **clip: Any) -> Any:
    fields = {"set": "history", "item": "x", "reference": "", "question": False}
    fields |= {"name": False, "hermes": False, "keys": []}
    return bench.Answer(bench.Clip(**(fields | clip)), text, 1.0, 0.1)


def score(*answers: Any) -> Metrics:
    metrics: Metrics = bench.score([*filler(), *answers], NAMES)
    return metrics


def filler() -> list[Any]:
    text = "Проверка"
    keys = [["проверка"]]
    return [answer(text, set="phrases", reference=text, keys=keys)] * 25


def test_lost_speech() -> None:
    reference = "а б в г д"
    assert score(answer("а д", reference=reference))["lost"] == 1
    assert score(answer("а г д", reference=reference))["lost"] == 0
    assert score(answer(" ", reference="да"))["lost"] == 1
    assert score(answer("...", reference="да"))["lost"] == 1
    assert score(answer("...", set="noise"))["noise"] == 1
    half = "вырос на полтора процента"
    assert bench.align(half, "вырос на процента") == (1, 1, 4)
    assert score(answer("вырос на процента", reference=half))["lost"] == 0
    assert score(answer("", reference="*"))["lost"] == 0
    assert score(answer("", set="noise"))["lost"] == 0
    assert score(answer("", set="terms", reference="да"))["lost"] == 1


def test_names() -> None:
    called = {"reference": "Приней, привет", "name": True}
    assert score(answer("Приней, привет", **called))["names"] == 1
    assert score(answer("Принеи привет", **called))["names"] == 1
    assert score(answer("Привет", **called))["names"] == 0
    asked = {"reference": "Спроси Хермеса", "hermes": True}
    assert score(answer("спроси хермеса", **asked))["hermes"] == 1
    assert score(answer("спроси Гермеса", **asked))["hermes"] == 0
    assert score(answer("спроси Хермес", **asked))["hermes"] == 0


def test_false_name() -> None:
    assert score(answer("Приней привет", reference="привет"))["false_names"] == 1
    assert score(answer("Хермесу привет", reference="привет"))["false_names"] == 1
    assert score(answer("Приней Хермес", set="noise"))["false_names"] == 2
    assert score(answer("Приней да", reference="Приней да"))["false_names"] == 0
    assert score(answer("Хермес да", reference="Приней да"))["false_names"] == 1
    assert (
        score(answer("Спроси Приней", reference="Спроси Хермеса"))["false_names"] == 1
    )
    swapped = score(answer("Хермес да", reference="Приней * да"))
    assert (swapped["false_names"], swapped["excused_names"]) == (0, 1)
    excused = score(answer("Приней да", reference="* да"))
    assert (excused["false_names"], excused["excused_names"]) == (0, 1)
    both = score(answer("Приней Приней да", reference="* да"))
    assert (both["false_names"], both["excused_names"]) == (1, 1)
    spoken = score(answer("Приней да", reference="Приней * да"))
    assert (spoken["false_names"], spoken["excused_names"]) == (0, 0)


def test_questions_terms_noise() -> None:
    metrics = score(
        answer("Готово?", reference="Готово?", question=True),
        answer("Готово.", reference="Готово?", question=True),
        answer("Готово?", reference="Готово."),
        answer("Проверь JSON", set="terms", reference="json", keys=[["json"]]),
        answer("Проверь джейсон", set="terms", reference="json", keys=[["json"]]),
        answer("", set="noise"),
        answer("Yeah.", set="noise"),
    )
    assert (metrics["questions"], metrics["false_questions"]) == (1, 1)
    assert metrics["terms"] == 1
    assert metrics["noise"] == 1


def test_phrase_metrics() -> None:
    metrics = score(
        answer(
            "Поезд в 19:45",
            set="phrases",
            reference="Поезд в двенадцать сорок пять",
            keys=[["двенадцать", "12"], ["поезд"]],
        )
    )
    assert metrics["phrases_complete"] == 25
    assert metrics["phrase_errors"] == 1
    assert metrics["phrase_words"] == 30
    assert metrics["phrase_cer"] > 0
    assert metrics["time_p50"] == metrics["time_p95"] == 0.1


DIGITS = {
    "01": ["Поставь будильник на 7:30 утра в понедельник."],
    "02": ["Купи 12 яиц и 2 литра молока по дороге домой."],
    "03": ["Переведи 150 рублей Анне Сергеевне.", "Переведи 150 ₽ Анне Сергеевне."],
    "06": ["День рождения у Ольги 23 марта.", "День рождения у Ольги 23-го марта."],
    "07": [
        "Отпуск начинается 1 июля 2027 года.",
        "Отпуск начинается 1-го июля 2027-го года.",
    ],
    "08": [
        "Запиши к врачу на 15 ноября в 10 часов.",
        "Запиши к врачу на 15-е ноября в 10 часов.",
    ],
    "09": [
        "Напомни оплатить квартиру до 5 числа следующего месяца.",
        "Напомни оплатить квартиру до 5-го числа следующего месяца.",
        "Напомни оплатить квартиру до 5го числа следующего месяца.",
    ],
    "10": [
        "Поезд в Казань отправляется в 12:45.",
        "Поезд в Казань отправляется в 12.45.",
    ],
    "11": [
        "В Екатеринбурге сейчас -8 градусов.",
        "В Екатеринбурге сейчас −8 градусов.",
        "В Екатеринбурге сейчас минус 8 градусов.",
    ],
    "18": ["Мне нужно 340 граммов муки для пирога."],
    "19": ["Номер заказа 86 42.", "Номер заказа 86-42."],
    "21": [
        "Конференция пройдёт с 10 по 12 февраля.",
        "Конференция пройдёт с 10-го по 12-е февраля.",
        "Конференция пройдёт с 10го по 12 февраля.",
    ],
    "22": ["В команде сейчас 47 человек и 3 стажёра."],
    "23": [
        "Закажи столик на 4 в ресторане у Патриарших прудов.",
        "Закажи столик на четырёх в ресторане у Патриарших прудов.",
    ],
    "24": [
        "Курс доллара вырос на 1,5 процента за неделю.",
        "Курс доллара вырос на 1,5% за неделю.",
        "Курс доллара вырос на 1.5% за неделю.",
        "Курс доллара вырос на один с половиной процента за неделю.",
    ],
    "25": [
        "Напомни Сергею про созвон в среду в 16:00.",
        "Напомни Сергею про созвон в среду в 16.00.",
    ],
}


@pytest.mark.parametrize("phrase", bench.load_corpus(), ids=lambda phrase: phrase.id)
def test_perfect_answers(phrase: Any) -> None:
    plain = phrase.text.lower().replace("ё", "е").rstrip(".?")
    for text in [phrase.text, plain, *DIGITS.get(phrase.id, [])]:
        perfect = answer(text, set="phrases", reference=phrase.text, keys=phrase.keys)
        assert bench.align(phrase.text, text)[:2] == (0, 0), text
        assert bench.cer(phrase.text, text) == 0, text
        assert bench.complete(perfect), text


@pytest.mark.parametrize("amount", ["2,5%", "два с половиной процента"])
def test_wrong_amount_is_incomplete(amount: str) -> None:
    phrase = next(phrase for phrase in bench.load_corpus() if phrase.id == "24")
    text = f"Курс доллара вырос на {amount} за неделю."
    wrong = answer(text, set="phrases", reference=phrase.text, keys=phrase.keys)
    assert not bench.complete(wrong)


def test_terms_corpus() -> None:
    phrases = bench.load_corpus(bench.CORPUS_TERMS)
    assert [phrase.id for phrase in phrases] == [f"t{n:02d}" for n in range(1, 21)]
    for phrase in phrases:
        assert all(bench.key_found(forms, phrase.text) for forms in phrase.keys)


def test_short_corpus() -> None:
    phrases = bench.load_corpus(bench.CORPUS_SHORT)
    assert [phrase.id for phrase in phrases] == [f"s{n:02d}" for n in range(1, 31)]
    assert len({phrase.text for phrase in phrases}) == 30
    counts = [len(bench.reference_words(phrase.text)) for phrase in phrases]
    assert set(counts) == {1, 2, 3}
    assert sum(counts) == 41
    for phrase in phrases:
        assert all(bench.key_found(forms, phrase.text) for forms in phrase.keys)


def tone(*parts: tuple[int, float]) -> rtc.AudioFrame:
    samples = array.array("h")
    for level, seconds in parts:
        samples.extend([level, -level] * round(24000 * seconds / 2))
    return rtc.AudioFrame(
        data=samples.tobytes(),
        sample_rate=24000,
        num_channels=1,
        samples_per_channel=len(samples),
    )


def test_short_loudness() -> None:
    speech = round(stt_ru.dbfs(-21))
    for level in (200, 9000):
        quiet = level // 20
        frame = bench.level_speech(tone((quiet, 0.2), (level, 0.4), (0, 0.2)))
        samples = array.array("h", bytes(frame.data))
        assert (frame.sample_rate, len(samples)) == (24000, 19200)
        assert samples[7200] == pytest.approx(speech, abs=1)
        assert samples[0] == pytest.approx(speech * quiet / level, abs=1)
        assert samples[-1] == 0
    spike = bench.level_speech(tone((100, 0.39), (12000, 0.0001)))
    assert stt_ru.peak(spike) == round(stt_ru.dbfs(-1))
    for empty in (tone((0, 0.2)), tone()):
        with pytest.raises(SystemExit, match="пустой"):
            bench.level_speech(empty)


def test_short_voices(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Any] = []

    class FakeTTS:
        async def aclose(self) -> None:
            pass

    def make(url: str, voice: str, language: str, **options: Any) -> FakeTTS:
        asked.append((url, voice, language, options))
        return FakeTTS()

    async def speak(tts: object, text: str) -> tuple[rtc.AudioFrame, float, float]:
        asked.append(text)
        return tone((1000, 0.2)), 0.0, 0.0

    monkeypatch.setattr(bench, "make_tts", make)
    monkeypatch.setattr(bench, "synthesize", speak)
    url = "http://127.0.0.1:9/v1"
    argv = ["--tts-url", url, "--model", "m", "--preset", "p", "--voice", "b"]
    assert command("short", *argv) == 0
    assert asked[0] == (url, "p", "ru", {"model": "m", "sample_rate": 24000})
    assert asked[1:] == [p.text for p in bench.load_corpus(bench.CORPUS_SHORT)]
    files = sorted(path.name for path in (home / "short").iterdir())
    assert files == [f"s{n:02d}-b.wav" for n in range(1, 31)]
    frame = stand.read_wav(home / "short" / "s01-b.wav")
    assert stt_ru.peak(frame) == round(stt_ru.dbfs(-21))


def test_extended_noise() -> None:
    old = stt_ru.synthetic_noise()
    sums = {n: hashlib.sha256(bytes(f.data)).hexdigest() for n, f in old.items()}
    assert {name: value[:16] for name, value in sums.items()} == NOISE_SUMS
    sounds = stt_ru.extended_noise()
    kinds = ("white", "brown", "clicks", "taps", "breath")
    seeds = range(104, 108)
    assert set(sounds) == {f"{kind}-{seed}" for kind in kinds for seed in seeds}
    assert len({bytes(f.data) for f in [*old.values(), *sounds.values()]}) == 25
    for frame in sounds.values():
        assert (frame.sample_rate, frame.samples_per_channel) == (16000, 48000)
    for seed in seeds:
        assert stt_ru.peak(sounds[f"taps-{seed}"]) == round(stt_ru.dbfs(-15))
        assert stt_ru.peak(sounds[f"breath-{seed}"]) == round(stt_ru.dbfs(-30))
        breath = array.array("h", bytes(sounds[f"breath-{seed}"].data))
        assert sum(sample != 0 for sample in breath) <= 2 * 0.8 * 16000
    again = stt_ru.extended_noise()
    assert all(bytes(again[n].data) == bytes(f.data) for n, f in sounds.items())


def test_consensus_draft(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    texts = {
        "gigaam-e2e-rnnt": ["В пять часов.", "Да", ""],
        "gigaam-e2e-ctc": ["в 5 часов", "Нет", ""],
        "qwen3-asr": ["В 5 часов", "Да", ""],
    }

    async def batch(
        base_url: str, frame: rtc.AudioFrame, model: str
    ) -> tuple[str, float]:
        return texts[model].pop(0), 0.1

    monkeypatch.setattr(bench, "recognize_batch", batch)
    monkeypatch.setattr(bench, "health", lambda url: {})
    assert command("consensus", "--base-url", "http://127.0.0.1:9/v1") == 0
    rows = bench.read_tsv(home / "reference" / "draft.tsv")
    assert [(row["set"], row["item"], row["text"]) for row in rows] == [
        ("history", "s1/a", "В пять часов."),
        ("history", "s1/b", ""),
        ("live", "001", ""),
    ]
    assert "СЕКРЕТ" not in (home / "reference" / "consensus.tsv").read_text()
    with pytest.raises(SystemExit, match="draft.tsv"):
        command("consensus", "--base-url", "http://127.0.0.1:9/v1")


def test_freeze(home: Path) -> None:
    write_draft(home, ROWS)
    assert command("freeze") == 0
    saved = json.loads((home / "reference" / "reference.json").read_text())
    assert saved["sha256"] == bench.digest(home / "reference" / "reference.tsv")
    assert saved["disputed"] == 1
    assert saved["frozen_at"]


@pytest.mark.parametrize(
    "row",
    [
        ["live", "001", "", "0", "0", "0"],
        ["live", "001", "Закрой дверь", "", "0", "0"],
        ["live", "001", "Закрой дверь", "0", "1", "0"],
        ["live", "001", "Закрой дверь", "0", "0", "1"],
        ["live", "002", "Закрой дверь", "0", "0", "0"],
    ],
)
def test_freeze_refuses_bad_rows(home: Path, row: list[str]) -> None:
    write_draft(home, [*ROWS[:2], row])
    with pytest.raises(SystemExit):
        command("freeze")
    assert not (home / "reference" / "reference.json").exists()


def test_freeze_refuses_after_run(home: Path) -> None:
    write_draft(home, ROWS)
    (home / "compare").mkdir()
    with pytest.raises(SystemExit, match="compare"):
        command("freeze")


def write_short(stt: Path) -> None:
    for phrase in bench.load_corpus(bench.CORPUS_SHORT):
        for voice in ("a", "b"):
            path = stt / "short" / f"{phrase.id}-{voice}.wav"
            stand.write_wav(path, tone((1000, 0.1)))


def test_freeze_sets(home: Path) -> None:
    path = home / "reference" / "sets.json"
    write_short(home)
    last = home / "short" / "s30-b.wav"
    last.unlink()
    with pytest.raises(SystemExit, match="s30-b"):
        command("freeze-sets")
    assert not path.exists()
    stand.write_wav(last, tone((1000, 0.1)))
    (home / "compare" / "run-2").mkdir(parents=True)
    with pytest.raises(SystemExit, match="run-2"):
        command("freeze-sets")
    (home / "compare" / "run-2").rmdir()
    (home / "compare" / "run-1").mkdir()
    assert command("freeze-sets") == 0
    saved = json.loads(path.read_text())
    assert (len(saved["sha256"]), saved["files"]) == (64, 80)
    assert saved["frozen_at"]
    with pytest.raises(SystemExit, match="sets.json"):
        command("freeze-sets")
    assert json.loads(path.read_text()) == saved
    path.unlink()
    stand.write_wav(last, tone((2000, 0.1)))
    assert command("freeze-sets") == 0
    assert json.loads(path.read_text())["sha256"] != saved["sha256"]
    assert not (home / "reference" / "reference.json").exists()


def test_run_needs_frozen_reference(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = fake_server(monkeypatch, "tinyasr", lambda n: "")
    with pytest.raises(SystemExit, match="freeze"):
        command(*run_args())
    write_draft(home, ROWS)
    command("freeze")
    reference = home / "reference" / "reference.tsv"
    frozen = reference.read_text(encoding="utf-8")
    reference.write_text(frozen + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="sha256"):
        command(*run_args())
    reference.write_text(frozen, encoding="utf-8")
    monkeypatch.setattr(bench, "changes", lambda: " M bench/stt_compare.py")
    with pytest.raises(SystemExit, match="незакоммиченные"):
        command(*run_args())
    assert calls == []
    assert not (home / "compare").exists()


def test_run_refuses_wrong_server(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_server(monkeypatch, "parakeet_tdt", lambda n: "")
    write_draft(home, ROWS)
    command("freeze")
    with pytest.raises(SystemExit, match="parakeet_tdt"):
        command(*run_args("tinyasr"))
    assert calls == []


def test_run_needs_every_file(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_server(monkeypatch, "tinyasr", lambda n: "")
    write_draft(home, ROWS)
    command("freeze")
    (home / "terms" / "t20.wav").unlink()
    with pytest.raises(SystemExit, match="t20"):
        command(*run_args())


def both_models(monkeypatch: pytest.MonkeyPatch, texts: list[str], run: str) -> None:
    for label, family in (("parakeet", "parakeet_tdt"), ("tinyasr", "tinyasr")):
        calls = fake_server(monkeypatch, family, lambda n: texts[n])
        assert command(*run_args(label, run)) == 0
        assert len(calls) == len(texts)


def full_run(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_draft(home, ROWS)
    command("freeze")
    both_models(monkeypatch, expected_answers(), "1")


def second_run(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_short(home)
    command("freeze-sets")
    short = [phrase.text for phrase in bench.load_corpus(bench.CORPUS_SHORT)]
    voices = ["...", "Приней.", *short[2:], *short[:29], ""]
    both_models(monkeypatch, [*expected_answers(), *voices, "Ага.", *[""] * 19], "2")


def test_run_2_needs_sets(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    full_run(home, monkeypatch)
    calls = fake_server(monkeypatch, "tinyasr", lambda n: "")
    with pytest.raises(SystemExit, match="freeze-sets"):
        command(*run_args(run="2"))
    write_short(home)
    command("freeze-sets")
    changed = home / "short" / "s07-a.wav"
    stand.write_wav(changed, tone((2000, 0.1)))
    with pytest.raises(SystemExit, match="sha256"):
        command(*run_args(run="2"))
    assert calls == []
    assert not (home / "compare" / "run-2").exists()


def test_run_2_scores_new_sets(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    full_run(home, monkeypatch)
    second_run(home, monkeypatch)
    first, second = (
        json.loads((home / "compare" / run / "tinyasr" / "metrics.json").read_text())
        for run in ("run-1", "run-2")
    )
    assert "short_lost" not in first
    assert (second["short_lost"], second["short_words"]) == (2, 82)
    assert (second["short_lost_a"], second["short_lost_b"]) == (1, 1)
    assert second["short_errors"] == 4
    assert (second["noise_ext"], second["new_false_names"]) == (1, 1)
    sets = json.loads((home / "reference" / "sets.json").read_text())
    assert second["sets_sha256"] == sets["sha256"]
    same = ("files", "files_sha256", "lost", "false_names", "noise", "questions")
    assert {key: first[key] for key in same} == {key: second[key] for key in same}
    assert (home / "compare" / "run-2" / "tinyasr" / "noise-ext.tsv").is_file()


def report_rows(printed: str) -> list[str]:
    table = printed.split("Для сведения")[0].splitlines()
    return [line for line in table if line.startswith("| ") and line[2].isdigit()]


def test_run_1_report_keeps_13_rows(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    full_run(home, monkeypatch)
    capsys.readouterr()
    command("report", "--run", "1")
    before = capsys.readouterr().out
    second_run(home, monkeypatch)
    capsys.readouterr()
    command("report", "--run", "1")
    assert capsys.readouterr().out == before
    assert len(report_rows(before)) == 13
    assert "коротк" not in before
    command("report", "--run", "2")
    after = capsys.readouterr().out
    assert [row.split(" | ")[0] for row in report_rows(after)] == [
        f"| {number}" for number in range(1, 17)
    ]
    assert "Слов в коротких репликах | 82 | 82 |" in after
    assert "Приней." not in after


def test_report_2_needs_equal_sets(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    full_run(home, monkeypatch)
    second_run(home, monkeypatch)
    change_metrics(home, "tinyasr", {"sets_sha256": "other"}, "run-2")
    with pytest.raises(SystemExit, match="sets_sha256"):
        command("report", "--run", "2")
    change_metrics(home, "parakeet", {"sets_sha256": "other"}, "run-2")
    with pytest.raises(SystemExit, match="наборах"):
        command("report", "--run", "2")
    sets = json.loads((home / "reference" / "sets.json").read_text())
    change = {"sets_sha256": sets["sha256"], "files_sha256": "other"}
    for label in ("parakeet", "tinyasr"):
        change_metrics(home, label, change, "run-2")
    with pytest.raises(SystemExit, match="прогона 1"):
        command("report", "--run", "2")


def test_run_saves_metrics(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    full_run(home, monkeypatch)
    folder = home / "compare" / "run-1" / "tinyasr"
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["commit"] == "c0ffee"
    assert metrics["family"] == "tinyasr"
    assert metrics["phrases_complete"] == 25
    assert metrics["phrase_errors"] == metrics["history_errors"] == 0
    assert (metrics["names"], metrics["hermes"], metrics["terms"]) == (1, 1, 20)
    assert metrics["lost"] == metrics["false_names"] == metrics["noise"] == 0
    assert metrics["rss_mib"] > 0
    with (folder / "history.tsv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    assert [row["item"] for row in rows] == ["s1/a", "s1/b"]
    with pytest.raises(SystemExit, match="run-1"):
        command(*run_args())


def test_process_readings(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = os.sysconf("SC_CLK_TCK")
    files = {
        "status": "Name:\tx\nVmHWM:\t 307200 kB\nVmRSS:\t 204800 kB\n",
        "stat": f"7 (a (b) c) S 1 2 3 4 5 6 7 8 9 10 {3 * ticks} {ticks} 99 99 0\n",
    }
    monkeypatch.setattr(bench, "read_proc", lambda pid_file, name: files[name])
    pid_file = home / "server.pid"
    assert bench.memory_mib(pid_file, "VmRSS") == 200
    assert bench.memory_mib(pid_file, "VmHWM") == 300
    assert bench.cpu_seconds(pid_file) == 4.0
    files["status"] = "Name:\tx\n"
    with pytest.raises(SystemExit, match="VmRSS"):
        bench.memory_mib(pid_file, "VmRSS")


def test_run_measures_cpu_on_phrases_only(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_draft(home, ROWS)
    command("freeze")
    calls = fake_server(monkeypatch, "tinyasr", lambda n: "")
    monkeypatch.setattr(bench, "cpu_seconds", lambda pid_file: len(calls) * 0.02)
    assert command(*run_args()) == 0
    path = home / "compare" / "run-1" / "tinyasr" / "metrics.json"
    metrics = json.loads(path.read_text())
    assert metrics["cpu_seconds"] == pytest.approx(0.5)
    assert metrics["phrase_seconds"] == pytest.approx(2.5)
    assert metrics["cpu_per_second"] == pytest.approx(0.2)
    assert metrics["speed"] == pytest.approx(1.0)
    assert metrics["rss_peak_mib"] >= metrics["rss_mib"] > 0
    assert metrics["rss_start_mib"] > 0


def good() -> tuple[Metrics, Metrics]:
    parakeet: Metrics = {
        "phrases_complete": 23,
        "phrase_errors": 8,
        "phrase_words": 210,
        "phrase_cer": 0.024,
        "history_errors": 5,
        "history_words": 105,
        "lost": 1,
        "names": 3,
        "hermes": 2,
        "false_names": 0,
        "terms": 15,
        "questions": 6,
        "false_questions": 1,
        "noise": 0,
        "time_p50": 0.28,
        "time_p95": 0.4,
        "rss_mib": 2225,
        "short_lost": 1,
        "short_errors": 3,
        "noise_ext": 1,
    }
    tinyasr = parakeet | {
        "phrases_complete": 22,
        "phrase_errors": 12,
        "phrase_cer": 0.039,
        "history_errors": 7,
        "lost": 0,
        "terms": 13,
        "questions": 5,
        "time_p50": 0.3,
        "time_p95": 0.45,
        "rss_mib": 500,
        "short_errors": 5,
    }
    return parakeet, tinyasr


def failed(parakeet: Metrics, tinyasr: Metrics) -> list[int]:
    return [row.number for row in bench.THRESHOLDS if not row.passed(tinyasr, parakeet)]


def test_verdict_passes_on_the_edge() -> None:
    assert [row.number for row in bench.THRESHOLDS] == list(range(1, 17))
    assert [row.since for row in bench.THRESHOLDS] == [1] * 13 + [2] * 3
    assert failed(*good()) == []


@pytest.mark.parametrize(
    ("number", "change"),
    [
        (1, {"phrases_complete": 21}),
        (2, {"phrase_errors": 13}),
        (3, {"phrase_cer": 0.0391}),
        (4, {"history_errors": 8}),
        (5, {"lost": 1}),
        (6, {"names": 2}),
        (7, {"hermes": 1}),
        (8, {"false_names": 1}),
        (9, {"terms": 12}),
        (10, {"questions": 4}),
        (10, {"false_questions": 2}),
        (11, {"noise": 1}),
        (12, {"time_p50": 0.301}),
        (12, {"time_p95": 0.451}),
        (13, {"rss_mib": 501}),
        (14, {"short_lost": 2}),
        (15, {"short_errors": 6}),
        (16, {"noise_ext": 2}),
    ],
)
def test_verdict_each_threshold(number: int, change: Metrics) -> None:
    parakeet, tinyasr = good()
    assert failed(parakeet, tinyasr | change) == [number]


def change_metrics(home: Path, label: str, change: Metrics, run: str = "run-1") -> None:
    path = home / "compare" / run / label / "metrics.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))


def test_report_has_no_transcripts(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    full_run(home, monkeypatch)
    calm = {"rss_mib": 100, "time_p50": 0.1, "time_p95": 0.1}
    change_metrics(home, "tinyasr", calm)
    assert command("report", "--run", "1") == 0
    change_metrics(home, "tinyasr", {"lost": 1, "excused_names": 4})
    assert command("report", "--run", "1") == 3
    printed = capsys.readouterr().out
    below = printed.split("Для сведения")[1]
    for title in ("Скорость", "Секунд процессора", "Память на старте", "Пик памяти"):
        assert title in below
    assert "не пройден" in printed
    assert "c0ffee" in printed
    assert "| 0 / 0 | 0 / 4 | да |" in printed
    for text in [*(row[2] for row in ROWS), *expected_answers()[1:-5]]:
        assert text not in printed
    for word in ("Приней, открой", "дверь", "погоду", "s1/a"):
        assert word not in printed


def test_report_needs_equal_runs(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="metrics.json"):
        command("report", "--run", "1")
    full_run(home, monkeypatch)
    for key in ("commit", "files_sha256", "reference_sha256"):
        path = home / "compare" / "run-1" / "tinyasr" / "metrics.json"
        saved = path.read_text()
        change_metrics(home, "tinyasr", {key: "other"})
        with pytest.raises(SystemExit, match=key):
            command("report", "--run", "1")
        path.write_text(saved)
    change_metrics(home, "tinyasr", {"lost": None})
    with pytest.raises(SystemExit, match="lost"):
        command("report", "--run", "1")
