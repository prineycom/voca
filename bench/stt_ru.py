import argparse
import array
import asyncio
import csv
import json
import math
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from audio_stand import (
    AUDIO_URL,
    BENCH_DIR,
    ROOT,
    STT_MODEL,
    health,
    make_stt,
    read_answer,
    read_line,
    read_wav,
    trim,
    write_wav,
)
from livekit import rtc
from livekit.agents import APIError, stt
from livekit.plugins import silero

from voca.speech.numbers import cardinal, normalize_numbers, ordinal

STT_DIR = BENCH_DIR / "stt"
CORPUS = ROOT / "bench" / "corpus" / "stt_ru.tsv"
MODELS_DIR = Path(os.environ.get("VOCA_MODELS_DIR", Path.home() / "models"))
SAMPLES_DIR = MODELS_DIR / "audio-cpp" / "samples"
FALLBACK_FILE = SAMPLES_DIR / "cat_Russian_0.wav"
FRAME_MS = 20
NOISE_RATE = 16000
NOISE_SECONDS = 3
SILENT_PEAK = 2000
PUNCT = re.compile(r"[^\w\s]|_")
LATIN = re.compile(r"[A-Za-z]")
DIGIT_ENDING = re.compile(
    r"(?<=\d)(?:-(?:[йеяюмх]|ти|ми|мя)"
    r"|-?(?:[оы]?й|[ое]?го|[ое]?му|[оы]е|ая|ую|[оеы]м|[иы]х))(?![\w])",
    re.IGNORECASE,
)
DOT_HOUR = re.compile(r"(?<![\d.])([01]?\d|2[0-3])\.00(?!\d|\.\d|\s*%)")
SPLIT_HOUR = re.compile(
    r"(?<![\d.,:-])(?<!\d )([01]?\d|2[0-3])[ -]00(?![ .,:-]?\d|\s*%)"
)
WORD_HOUR = re.compile(
    rf"\b({'|'.join(cardinal(hour) for hour in range(24))}) 00(?![ .,:-]?\d|\s*%)",
    re.IGNORECASE,
)
DOT_DECIMAL = re.compile(r"(?<![\w.])(\d+)\.(\d)(?!\d|\.\d)")
HALF = re.compile(r"\b(\d+) с половиной\b")


@dataclass
class Phrase:
    id: str
    text: str
    keys: list[list[str]]


@dataclass
class Result:
    seconds: float
    batch_time: float
    batch_text: str
    adapter_text: str
    finals: int

    @property
    def rtf(self) -> float:
        return self.batch_time / self.seconds


def peak(frame: rtc.AudioFrame) -> int:
    samples = array.array("h", bytes(frame.data))
    return max((abs(sample) for sample in samples), default=0)


def duration(frame: rtc.AudioFrame) -> float:
    return frame.samples_per_channel / frame.sample_rate


def load_corpus(path: Path = CORPUS) -> list[Phrase]:
    phrases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        id_, text, keys = line.split("\t")
        phrases.append(Phrase(id_, text, [key.split("/") for key in keys.split("|")]))
    return phrases


def normalize(text: str) -> str:
    text = PUNCT.sub(" ", text.lower().replace("ё", "е"))
    return " ".join(text.split())


@cache
def number_words() -> dict[str, str]:
    values = [*range(21), *range(30, 100, 10), *range(100, 1001, 100)]
    words = {
        normalize(form(value, case, gender)): str(value)
        for value in values
        for form in (cardinal, ordinal)
        for case in "ngdaip"
        for gender in "mfn"
    }
    return words | {
        "двое": "2",
        "четверо": "4",
        "четверых": "4",
        "тысячи": "1000",
        "тысяч": "1000",
        "полтора": "1,5",
        "полторы": "1,5",
        "полутора": "1,5",
    }


def spell_numbers(text: str) -> str:
    text = DOT_HOUR.sub(r"\1:00", DIGIT_ENDING.sub("", text))
    text = SPLIT_HOUR.sub(r"\1:00", text)
    text = WORD_HOUR.sub(r"\1 ноль-ноль", text)
    return normalize_numbers(DOT_DECIMAL.sub(r"\1,\2", text))


def fold_numbers(text: str) -> str:
    words = normalize(spell_numbers(text)).split()
    folded = " ".join(number_words().get(word, word) for word in words)
    return HALF.sub(r"\1,5", folded)


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (left != right),
                )
            )
        previous = current
    return previous[-1]


def error_rate(reference: Sequence[str], hypothesis: Sequence[str]) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(reference, hypothesis) / len(reference)


def wer(reference: str, hypothesis: str) -> float:
    return error_rate(fold_numbers(reference).split(), fold_numbers(hypothesis).split())


def cer(reference: str, hypothesis: str) -> float:
    return error_rate(
        fold_numbers(reference).replace(" ", ""),
        fold_numbers(hypothesis).replace(" ", ""),
    )


def p95(times: list[float]) -> float:
    return statistics.quantiles(times, n=20)[18] if len(times) > 1 else times[0]


def has_question(text: str) -> bool:
    return "?" in text


def has_latin(text: str) -> bool:
    return LATIN.search(text) is not None


def key_found(forms: list[str], text: str) -> bool:
    padded = f" {normalize(text)} "
    return any(f" {normalize(form)} " in padded for form in forms)


def split_frames(frame: rtc.AudioFrame) -> list[rtc.AudioFrame]:
    step = frame.sample_rate * FRAME_MS // 1000
    data = bytes(frame.data)
    width = 2 * frame.num_channels
    frames = []
    for start in range(0, frame.samples_per_channel, step):
        count = min(step, frame.samples_per_channel - start)
        frames.append(
            rtc.AudioFrame(
                data=data[start * width : (start + count) * width],
                sample_rate=frame.sample_rate,
                num_channels=frame.num_channels,
                samples_per_channel=count,
            )
        )
    return frames


def silence(sample_rate: int, seconds: float) -> rtc.AudioFrame:
    count = int(sample_rate * seconds)
    return rtc.AudioFrame(
        data=b"\0\0" * count,
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=count,
    )


async def recognize_batch(
    base_url: str, frame: rtc.AudioFrame, model: str = STT_MODEL
) -> tuple[str, float]:
    recognizer = make_stt(base_url, model)
    start = time.perf_counter()
    event = await recognizer.recognize(frame)
    elapsed = time.perf_counter() - start
    await recognizer.aclose()
    return event.alternatives[0].text if event.alternatives else "", elapsed


async def recognize_adapter(
    base_url: str, frame: rtc.AudioFrame, vad: silero.VAD, model: str
) -> tuple[str, int]:
    adapter = stt.StreamAdapter(stt=make_stt(base_url, model), vad=vad)
    stream = adapter.stream()
    texts: list[str] = []

    async def collect() -> None:
        async for event in stream:
            if (
                event.type == stt.SpeechEventType.FINAL_TRANSCRIPT
                and event.alternatives
            ):
                texts.append(event.alternatives[0].text)

    task = asyncio.create_task(collect())
    for chunk in split_frames(frame):
        stream.push_frame(chunk)
    for chunk in split_frames(silence(frame.sample_rate, 1.0)):
        stream.push_frame(chunk)
    stream.end_input()
    await task
    await stream.aclose()
    await adapter.aclose()
    return " ".join(t for t in texts if t), len(texts)


async def run_both(base_url: str, path: Path, vad: silero.VAD, model: str) -> Result:
    frame = read_wav(path)
    batch_text, batch_time = await recognize_batch(base_url, frame, model)
    adapter_text, finals = await recognize_adapter(base_url, frame, vad, model)
    return Result(duration(frame), batch_time, batch_text, adapter_text, finals)


def out_dir(model: str) -> Path:
    return STT_DIR if model == STT_MODEL else STT_DIR / model


def dbfs(level: float) -> float:
    return 32767 * 10 ** (level / 20)


def scaled(values: list[float], level: float) -> list[int]:
    top = max(abs(value) for value in values)
    return [round(value / top * dbfs(level)) for value in values]


def pcm_frame(samples: list[int]) -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=array.array("h", samples).tobytes(),
        sample_rate=NOISE_RATE,
        num_channels=1,
        samples_per_channel=len(samples),
    )


def synthetic_noise(seed: int = 103) -> dict[str, rtc.AudioFrame]:
    rng = random.Random(seed)
    count = NOISE_RATE * NOISE_SECONDS
    white = [rng.uniform(-1.0, 1.0) for _ in range(count)]
    brown = []
    total = 0.0
    for value in white:
        total += value
        brown.append(total)
    hum = [
        sum(
            weight * math.sin(2 * math.pi * frequency * n / NOISE_RATE)
            for frequency, weight in ((50, 1.0), (100, 0.5), (150, 0.25))
        )
        for n in range(count)
    ]
    clicks = [0] * count
    width = NOISE_RATE * 2 // 1000
    for _ in range(10):
        start = rng.randrange(count - width)
        for k in range(width):
            sign = 1 if k % 2 == 0 else -1
            clicks[start + k] = round(sign * dbfs(-12) * (1 - k / width))
    return {
        "silence": pcm_frame([0] * count),
        "white": pcm_frame(scaled(white, -40)),
        "brown": pcm_frame(scaled(brown, -35)),
        "hum": pcm_frame(scaled(hum, -35)),
        "clicks": pcm_frame(clicks),
    }


def noise_taps(rng: random.Random) -> rtc.AudioFrame:
    count = NOISE_RATE * NOISE_SECONDS
    width = NOISE_RATE * 30 // 1000
    values = [0.0] * count
    for _ in range(8):
        start = rng.randrange(count - width)
        for k in range(width):
            values[start + k] = rng.uniform(-1.0, 1.0) * (1 - k / width)
    return pcm_frame(scaled(values, -15))


def noise_breath(rng: random.Random) -> rtc.AudioFrame:
    values = [0.0] * (NOISE_RATE * NOISE_SECONDS)
    width = NOISE_RATE * 8 // 10
    for start in (NOISE_RATE * 4 // 10, NOISE_RATE * 18 // 10):
        for k in range(width):
            envelope = math.sin(math.pi * k / width) ** 2
            values[start + k] = rng.uniform(-1.0, 1.0) * envelope
    return pcm_frame(scaled(values, -30))


def extended_noise() -> dict[str, rtc.AudioFrame]:
    sounds = {}
    for seed in range(104, 108):
        base = synthetic_noise(seed)
        for kind in ("white", "brown", "clicks"):
            sounds[f"{kind}-{seed}"] = base[kind]
        sounds[f"taps-{seed}"] = noise_taps(random.Random(seed))
        sounds[f"breath-{seed}"] = noise_breath(random.Random(seed))
    return sounds


def write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def load_vad() -> silero.VAD:
    vad = silero.VAD.load(min_silence_duration=0.3)
    assert isinstance(vad, silero.VAD)
    return vad


async def cmd_samples(args: argparse.Namespace) -> int:
    files = sorted(SAMPLES_DIR.glob("*Russian*.wav"))
    if not files:
        print(f"нет образцов {SAMPLES_DIR}/*Russian*.wav")
        return 1
    vad = load_vad()
    rows = []
    skipped = []
    failed = 0
    for path in files:
        level = peak(read_wav(path))
        if level < SILENT_PEAK:
            print(f"{path.name}\tskip: пик {level} < {SILENT_PEAK}")
            skipped.append(path.name)
            rows.append([path.name, "", "", "", "", "", "", f"skip peak {level}"])
            continue
        try:
            result = await run_both(args.base_url, path, vad, args.model)
        except (APIError, RuntimeError) as exc:
            print(f"{path.name}: ошибка {exc!r}")
            failed = 1
            continue
        if not result.batch_text.strip() or not result.adapter_text.strip():
            failed = 1
        print(
            f"{path.name}\t{result.seconds:.2f} с\tбатч {result.batch_time:.3f} с"
            f"\tRTF {result.rtf:.3f}\tфиналов {result.finals}"
        )
        print(f"  батч:    {result.batch_text}")
        print(f"  адаптер: {result.adapter_text}")
        rows.append(
            [
                path.name,
                f"{result.seconds:.3f}",
                f"{result.batch_time:.3f}",
                f"{result.rtf:.4f}",
                result.batch_text,
                result.adapter_text,
                str(result.finals),
                "ok",
            ]
        )
    write_tsv(
        out_dir(args.model) / "samples.tsv",
        ["file", "seconds", "batch_s", "rtf", "batch", "adapter", "finals", "status"],
        rows,
    )
    if skipped:
        print(f"пропущено тихих образцов {len(skipped)}: {', '.join(skipped)}")
    rtfs = [float(row[3]) for row in rows if row[7] == "ok"]
    if rtfs:
        print(
            f"распознано файлов {len(rtfs)}, RTF медиана {statistics.median(rtfs):.3f},"
            f" максимум {max(rtfs):.3f}"
        )
    return failed


async def cmd_recordings(args: argparse.Namespace) -> int:
    vad = load_vad()
    rows = []
    failed = 0
    complete = 0
    rtfs = []
    wers = []
    cers = []
    times = []
    for phrase in load_corpus():
        path = STT_DIR / f"{phrase.id}.wav"
        if not path.exists():
            continue
        try:
            result = await run_both(args.base_url, path, vad, args.model)
        except (APIError, RuntimeError) as exc:
            print(f"{phrase.id}: ошибка {exc!r}")
            failed = 1
            continue
        if not result.batch_text.strip():
            failed = 1
        found = [k for k in phrase.keys if key_found(k, result.batch_text)]
        missing = [k for k in phrase.keys if k not in found]
        if not missing:
            complete += 1
        word_rate = wer(phrase.text, result.batch_text)
        char_rate = cer(phrase.text, result.batch_text)
        rtfs.append(result.rtf)
        wers.append(word_rate)
        cers.append(char_rate)
        times.append(result.batch_time)
        print(
            f"{phrase.id}\tключи {len(found)}/{len(phrase.keys)}\tRTF {result.rtf:.3f}"
            f"\tWER {word_rate:.3f}\tCER {char_rate:.3f}"
        )
        print(f"  эталон:  {phrase.text}")
        print(f"  батч:    {result.batch_text}")
        print(f"  адаптер: {result.adapter_text}")
        if missing:
            print(f"  нет: {', '.join('/'.join(k) for k in missing)}")
        rows.append(
            [
                phrase.id,
                phrase.text,
                result.batch_text,
                result.adapter_text,
                f"{len(found)}/{len(phrase.keys)}",
                "|".join("/".join(k) for k in missing),
                f"{result.rtf:.4f}",
                f"{word_rate:.4f}",
                f"{char_rate:.4f}",
                f"{result.batch_time:.3f}",
            ]
        )
    if not rows:
        print(f"нет записей {STT_DIR}/<id>.wav: stt_ru.py record")
        return 1
    write_tsv(
        out_dir(args.model) / "recordings.tsv",
        [
            "id",
            "reference",
            "batch",
            "adapter",
            "keys",
            "missing",
            "rtf",
            "wer",
            "cer",
            "batch_s",
        ],
        rows,
    )
    print(
        f"фраз с полным набором ключей {complete}/{len(rows)},"
        f" RTF медиана {statistics.median(rtfs):.3f},"
        f" WER {statistics.mean(wers):.3f}, CER {statistics.mean(cers):.3f},"
        f" батч p50 {statistics.median(times):.3f} с, p95 {p95(times):.3f} с"
    )
    return failed


async def cmd_noise(args: argparse.Namespace) -> int:
    vad = load_vad()
    rows = []
    failed = 0
    for name, frame in synthetic_noise().items():
        path = STT_DIR / "synthetic" / f"{name}.wav"
        write_wav(path, frame)
        try:
            result = await run_both(args.base_url, path, vad, args.model)
        except (APIError, RuntimeError) as exc:
            print(f"{name}: ошибка {exc!r}")
            failed = 1
            continue
        texts = [result.batch_text, result.adapter_text]
        print(f"{name}\n  батч:    {texts[0]}\n  адаптер: {texts[1]}")
        flags = [bool(text.strip()) for text in texts] + [has_latin(t) for t in texts]
        rows.append([name, *texts, *(str(int(flag)) for flag in flags)])
    write_tsv(
        out_dir(args.model) / "noise.tsv",
        [
            "id",
            "batch",
            "adapter",
            "nonempty_batch",
            "nonempty_adapter",
            "latin_batch",
            "latin_adapter",
        ],
        rows,
    )
    nonempty = [sum(row[i] == "1" for row in rows) for i in (3, 4)]
    latin = [sum(row[i] == "1" for row in rows) for i in (5, 6)]
    print(
        f"звуков {len(rows)}, непустых батч {nonempty[0]}, адаптер {nonempty[1]};"
        f" с латиницей батч {latin[0]}, адаптер {latin[1]}"
    )
    return failed


async def cmd_utterances(args: argparse.Namespace) -> int:
    root = args.path.expanduser()
    index = root / "index.jsonl"
    if not index.is_file():
        print(f"нет списка записей {index}")
        return 1
    rows = []
    matched = 0
    missing = 0
    for line in index.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        item = f"{entry['session_id']}/{entry['item_id']}"
        path = root / f"{item}.wav"
        if not path.is_file():
            missing += 1
            continue
        try:
            text, _ = await recognize_batch(args.base_url, read_wav(path), args.model)
        except (APIError, RuntimeError) as exc:
            print(f"{item}: ошибка {exc!r}")
            return 1
        before = " ".join(segment["text"] for segment in entry["segments"])
        if normalize(before) == normalize(text):
            matched += 1
        print(f"{item}\n  было:  {before}\n  стало: {text}")
        rows.append([item, before, text, str(entry["seconds"])])
    if not rows:
        print(f"нет записей с файлами в {root}")
        return 1
    write_tsv(
        STT_DIR / "utterances" / args.model.replace("/", "_") / "utterances.tsv",
        ["item", "saved", "new", "seconds"],
        rows,
    )
    print(f"записей {len(rows)}, совпало {matched}, без файла {missing}")
    return 0


def rtf5_file(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    for path in sorted(STT_DIR.glob("*.wav")):
        if duration(read_wav(path)) >= 5.0:
            return path
    return FALLBACK_FILE


async def rtf5_times(base_url: str, path: Path, repeat: int, model: str) -> list[float]:
    segment = trim(read_wav(path), 5.0)
    times = []
    for _ in range(repeat):
        text, elapsed = await recognize_batch(base_url, segment, model)
        if not text.strip():
            raise RuntimeError(f"пустой текст на {path}")
        times.append(elapsed)
    return times


async def cmd_rtf5(args: argparse.Namespace) -> int:
    path = rtf5_file(args.file)
    times = await rtf5_times(args.base_url, path, args.repeat, args.model)
    rtfs = [t / 5.0 for t in times]
    print(
        f"{path} сегмент 5 с × {args.repeat}: RTF медиана {statistics.median(rtfs):.3f},"
        f" максимум {max(rtfs):.3f}"
    )
    return 0


def record_one(path: Path, target: str | None) -> None:
    command = ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16"]
    if target:
        command += ["--target", target]
    command.append(str(path))
    process = subprocess.Popen(command)
    read_line("  запись… Enter — стоп ")
    process.send_signal(signal.SIGINT)
    process.wait()
    print(f"  {path.name}: {duration(read_wav(path)):.2f} с")


def cmd_record(args: argparse.Namespace) -> int:
    STT_DIR.mkdir(parents=True, exist_ok=True)
    phrases = load_corpus()
    if args.start:
        phrases = [p for p in phrases if p.id >= args.start.zfill(2)]
    for phrase in phrases:
        path = STT_DIR / f"{phrase.id}.wav"
        print(f"\n{phrase.id}. {phrase.text}")
        while True:
            exists = path.exists()
            prompt = (
                "  файл есть: Enter — дальше, r — перезаписать, q — выйти "
                if exists
                else "  Enter — начать, q — выйти "
            )
            answer = read_answer(prompt)
            if answer == "q":
                return 0
            if exists and answer != "r":
                break
            record_one(path, args.target)
            again = read_answer("  Enter — дальше, r — перезаписать, q — выйти ")
            if again == "q":
                return 0
            if again != "r":
                break
    print("все фразы записаны")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="G1: русский STT через audiocpp_server"
    )
    parser.add_argument("--base-url", default=AUDIO_URL)
    parser.add_argument("--model", default=STT_MODEL)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("samples")
    record = sub.add_parser("record")
    record.add_argument("--from", dest="start")
    record.add_argument("--target")
    sub.add_parser("recordings")
    sub.add_parser("noise")
    rtf5 = sub.add_parser("rtf5")
    rtf5.add_argument("--file", type=Path)
    rtf5.add_argument("--repeat", type=int, default=5)
    utterances = sub.add_parser("utterances")
    utterances.add_argument("--model", default=argparse.SUPPRESS)
    utterances.add_argument("--path", type=Path, default=Path("~/.voca/recordings"))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "record":
        return cmd_record(args)
    if args.command != "utterances":
        health(args.base_url)
    commands = {
        "samples": cmd_samples,
        "recordings": cmd_recordings,
        "noise": cmd_noise,
        "rtf5": cmd_rtf5,
        "utterances": cmd_utterances,
    }
    try:
        return asyncio.run(commands[args.command](args))
    except (APIError, RuntimeError) as exc:
        print(f"ошибка: {exc!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
