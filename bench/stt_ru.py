import argparse
import array
import asyncio
import csv
import hashlib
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

STT_DIR = BENCH_DIR / "stt"
CORPUS = ROOT / "bench" / "corpus" / "stt_ru.tsv"
CORPUS_INTONATION = ROOT / "bench" / "corpus" / "stt_ru_intonation.tsv"
CORPUS_NOISE = ROOT / "bench" / "corpus" / "stt_noise.tsv"
SETS = {
    "intonation": (CORPUS_INTONATION, STT_DIR / "intonation"),
    "noise": (CORPUS_NOISE, STT_DIR / "noise"),
}
HINTS = {
    "statement": "скажите как утверждение, ровно",
    "intonation": "скажите как вопрос, только интонацией",
    "wh": "скажите как обычный вопрос",
    "noise": "сделайте звук, не говорите",
    "backchannel": "скажите это коротко, как в разговоре",
    "background": "включите и запишите фон, сами молчите",
}
MODELS_DIR = Path(os.environ.get("VOCA_MODELS_DIR", Path.home() / "models"))
SAMPLES_DIR = MODELS_DIR / "audio-cpp" / "samples"
FALLBACK_FILE = SAMPLES_DIR / "cat_Russian_0.wav"
FRAME_MS = 20
NOISE_RATE = 16000
NOISE_SECONDS = 3
SILENT_PEAK = 2000
PUNCT = re.compile(r"[^\w\s]|_")
LATIN = re.compile(r"[A-Za-z]")


@dataclass
class Phrase:
    id: str
    text: str
    keys: list[list[str]]


@dataclass
class GuideItem:
    id: str
    text: str
    kind: str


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


def load_corpus() -> list[Phrase]:
    phrases = []
    for line in CORPUS.read_text(encoding="utf-8").splitlines():
        id_, text, keys = line.split("\t")
        phrases.append(Phrase(id_, text, [key.split("/") for key in keys.split("|")]))
    return phrases


def load_guide_corpus(path: Path) -> list[GuideItem]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        id_, text, kind = line.split("\t")
        items.append(GuideItem(id_, text, kind))
    return items


def normalize(text: str) -> str:
    text = PUNCT.sub(" ", text.lower().replace("ё", "е"))
    return " ".join(text.split())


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
    return error_rate(normalize(reference).split(), normalize(hypothesis).split())


def cer(reference: str, hypothesis: str) -> float:
    return error_rate(
        normalize(reference).replace(" ", ""), normalize(hypothesis).replace(" ", "")
    )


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
    client = make_stt(base_url, model)
    start = time.perf_counter()
    event = await client.recognize(frame)
    elapsed = time.perf_counter() - start
    await client.aclose()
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


def noise_error(kind: str, text: str) -> bool:
    if kind == "noise":
        return bool(text.strip())
    if kind == "backchannel":
        return has_latin(text)
    return False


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
    p95 = statistics.quantiles(times, n=20)[18] if len(times) > 1 else times[0]
    print(
        f"фраз с полным набором ключей {complete}/{len(rows)},"
        f" RTF медиана {statistics.median(rtfs):.3f},"
        f" WER {statistics.mean(wers):.3f}, CER {statistics.mean(cers):.3f},"
        f" батч p50 {statistics.median(times):.3f} с, p95 {p95:.3f} с"
    )
    return failed


def question_summary(rows: list[list[str]]) -> dict[str, tuple[int, int]]:
    summary: dict[str, tuple[int, int]] = {}
    for row in rows:
        kind = row[1]
        for side, text in (("batch", row[3]), ("adapter", row[4])):
            key = f"{kind}_{side}"
            marked, total = summary.get(key, (0, 0))
            summary[key] = (marked + has_question(text), total + 1)
    return summary


async def cmd_intonation(args: argparse.Namespace) -> int:
    corpus, directory = SETS["intonation"]
    vad = load_vad()
    rows = []
    failed = 0
    for item in load_guide_corpus(corpus):
        path = directory / f"{item.id}.wav"
        if not path.exists():
            continue
        try:
            result = await run_both(args.base_url, path, vad, args.model)
        except (APIError, RuntimeError) as exc:
            print(f"{item.id}: ошибка {exc!r}")
            failed = 1
            continue
        if not result.batch_text.strip():
            failed = 1
        q_batch = has_question(result.batch_text)
        q_adapter = has_question(result.adapter_text)
        word_rate = wer(item.text, result.batch_text)
        print(
            f"{item.id}\t{item.kind}\t«?» батч {'да' if q_batch else 'нет'},"
            f" адаптер {'да' if q_adapter else 'нет'}\tWER {word_rate:.3f}"
        )
        print(f"  эталон:  {item.text}")
        print(f"  батч:    {result.batch_text}")
        print(f"  адаптер: {result.adapter_text}")
        rows.append(
            [
                item.id,
                item.kind,
                item.text,
                result.batch_text,
                result.adapter_text,
                str(int(q_batch)),
                str(int(q_adapter)),
                f"{word_rate:.4f}",
                f"{result.batch_time:.3f}",
            ]
        )
    if not rows:
        print(f"нет записей {directory}/<id>.wav: stt_ru.py guide --set intonation")
        return 1
    write_tsv(
        out_dir(args.model) / "intonation.tsv",
        [
            "id",
            "kind",
            "reference",
            "batch",
            "adapter",
            "q_batch",
            "q_adapter",
            "wer",
            "batch_s",
        ],
        rows,
    )
    summary = question_summary(rows)
    labels = {
        "intonation": "«?» на вопросах по интонации",
        "statement": "лишний «?» на утверждениях",
        "wh": "«?» на контрольных",
    }
    for kind, label in labels.items():
        batch = summary.get(f"{kind}_batch", (0, 0))
        adapter = summary.get(f"{kind}_adapter", (0, 0))
        print(f"{label}: батч {batch[0]}/{batch[1]}, адаптер {adapter[0]}/{adapter[1]}")
    return failed


async def cmd_noise(args: argparse.Namespace) -> int:
    vad = load_vad()
    sounds = []
    for name, frame in synthetic_noise().items():
        path = STT_DIR / "synthetic" / f"{name}.wav"
        write_wav(path, frame)
        sounds.append(("synthetic", name, "noise", path))
    corpus, directory = SETS["noise"]
    for item in load_guide_corpus(corpus):
        path = directory / f"{item.id}.wav"
        if path.exists():
            sounds.append(("room", item.id, item.kind, path))
    rows = []
    failed = 0
    for source, id_, kind, path in sounds:
        try:
            result = await run_both(args.base_url, path, vad, args.model)
        except (APIError, RuntimeError) as exc:
            print(f"{source} {id_}: ошибка {exc!r}")
            failed = 1
            continue
        flags = [
            bool(result.batch_text.strip()),
            bool(result.adapter_text.strip()),
            has_latin(result.batch_text),
            has_latin(result.adapter_text),
        ]
        print(f"{source} {id_}\t{kind}")
        print(f"  батч:    {result.batch_text}")
        print(f"  адаптер: {result.adapter_text}")
        rows.append(
            [
                source,
                id_,
                kind,
                result.batch_text,
                result.adapter_text,
                *(str(int(flag)) for flag in flags),
            ]
        )
    write_tsv(
        out_dir(args.model) / "noise.tsv",
        [
            "source",
            "id",
            "kind",
            "batch",
            "adapter",
            "nonempty_batch",
            "nonempty_adapter",
            "latin_batch",
            "latin_adapter",
        ],
        rows,
    )
    for source in ("synthetic", "room"):
        part = [row for row in rows if row[0] == source]
        if not part:
            continue
        nonempty = [sum(row[i] == "1" for row in part) for i in (5, 6)]
        latin = [sum(row[i] == "1" for row in part) for i in (7, 8)]
        errors = [sum(noise_error(row[2], row[i]) for row in part) for i in (3, 4)]
        print(
            f"{source}: звуков {len(part)}, непустых батч {nonempty[0]},"
            f" адаптер {nonempty[1]}; с латиницей батч {latin[0]},"
            f" адаптер {latin[1]}; ошибок батч {errors[0]}, адаптер {errors[1]}"
        )
    return failed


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
    try:
        read_line("  запись… Enter — стоп ")
    finally:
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


def first_missing(items: list[GuideItem], directory: Path) -> int:
    for index, item in enumerate(items):
        if not (directory / f"{item.id}.wav").exists():
            return index
    return len(items)


def write_sha256(directory: Path) -> Path:
    path = directory / "recordings.sha256"
    lines = [
        f"{hashlib.sha256(wav.read_bytes()).hexdigest()}  {wav.name}\n"
        for wav in sorted(directory.glob("*.wav"))
    ]
    path.write_text("".join(lines))
    return path


def play(path: Path) -> None:
    subprocess.run(["pw-play", str(path)], check=False)


def guide_record(path: Path, target: str | None) -> None:
    try:
        record_one(path, target)
    except (KeyboardInterrupt, EOFError):
        path.unlink(missing_ok=True)
        raise


def guide_item(path: Path, target: str | None) -> str:
    answer = read_answer("  Enter — начать, s — пропустить, q — выйти ")
    if answer in ("q", "s"):
        return answer
    guide_record(path, target)
    while True:
        again = read_answer(
            "  Enter — дальше, p — прослушать, r — перезаписать, q — выйти "
        )
        if again == "q":
            return "q"
        if again == "p":
            play(path)
        elif again == "r":
            guide_record(path, target)
        else:
            return ""


def cmd_guide(args: argparse.Namespace) -> int:
    corpus, directory = SETS[args.set]
    directory.mkdir(parents=True, exist_ok=True)
    items = load_guide_corpus(corpus)
    skipped = 0
    try:
        for index in range(first_missing(items, directory), len(items)):
            item = items[index]
            path = directory / f"{item.id}.wav"
            if path.exists():
                continue
            print(f"\nШаг {index + 1} из {len(items)} · {item.kind}")
            print(f"  {item.text}")
            print(f"  {HINTS[item.kind]}")
            answer = guide_item(path, args.target)
            if answer == "q":
                break
            if answer == "s":
                skipped += 1
    finally:
        sums = write_sha256(directory)
        recorded = sum((directory / f"{item.id}.wav").exists() for item in items)
        print(f"\nзаписано {recorded} из {len(items)}, пропущено {skipped}; {sums}")
    return 0


def main() -> int:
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
    guide = sub.add_parser("guide")
    guide.add_argument("--set", required=True, choices=sorted(SETS))
    guide.add_argument("--target")
    sub.add_parser("recordings")
    sub.add_parser("intonation")
    sub.add_parser("noise")
    rtf5 = sub.add_parser("rtf5")
    rtf5.add_argument("--file", type=Path)
    rtf5.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.command == "record":
        return cmd_record(args)
    if args.command == "guide":
        return cmd_guide(args)
    health(args.base_url)
    commands = {
        "samples": cmd_samples,
        "recordings": cmd_recordings,
        "intonation": cmd_intonation,
        "noise": cmd_noise,
        "rtf5": cmd_rtf5,
    }
    try:
        return asyncio.run(commands[args.command](args))
    except (APIError, RuntimeError) as exc:
        print(f"ошибка: {exc!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
