import argparse
import array
import asyncio
import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from audio_stand import (
    ROOT,
    STT_MODEL,
    health,
    make_tts,
    read_wav,
    synthesize,
    write_wav,
)
from livekit import rtc
from livekit.agents import APIError
from stt_ru import (
    CORPUS,
    FALLBACK_FILE,
    STT_DIR,
    cer,
    dbfs,
    duration,
    extended_noise,
    fold_numbers,
    has_question,
    key_found,
    load_corpus,
    load_vad,
    normalize,
    p95,
    peak,
    recognize_adapter,
    recognize_batch,
    spell_numbers,
    split_frames,
    synthetic_noise,
    write_tsv,
)

from voca.config import Settings
from voca.conversation.verdict import named, words

CORPUS_TERMS = ROOT / "bench" / "corpus" / "stt_ru_terms.tsv"
CORPUS_SHORT = ROOT / "bench" / "corpus" / "stt_ru_short.tsv"
RECORDINGS = Path("~/.voca/recordings").expanduser()
REFERENCE_MODELS = ("gigaam-e2e-rnnt", "gigaam-e2e-ctc", "qwen3-asr")
FAMILIES = {
    "parakeet": "parakeet_tdt",
    "tinyasr": "tinyasr",
    "tinyasr-nobias": "tinyasr",
}
DRAFT_HEADER = ["set", "item", "text", "question", "name", "hermes"]
WILD = "*"
HERMES = "хермес"
LOST_WORDS = 3
VOICES = ("a", "b")
SPEECH_LEVEL = -21
PEAK_LEVEL = -1

Metrics = dict[str, Any]


@dataclass(frozen=True)
class Threshold:
    number: int
    title: str
    rule: str
    keys: tuple[str, ...]
    passed: Callable[[Metrics, Metrics], bool]
    since: int = 1


THRESHOLDS = (
    Threshold(
        1,
        "Прочитанные фразы со всеми ключевыми словами",
        "не меньше 22 из 25",
        ("phrases_complete",),
        lambda new, old: new["phrases_complete"] >= 22,
    ),
    Threshold(
        2,
        "Ошибки в словах на прочитанных фразах",
        "не больше чем у Parakeet + 4",
        ("phrase_errors",),
        lambda new, old: new["phrase_errors"] <= old["phrase_errors"] + 4,
    ),
    Threshold(
        3,
        "Ошибки в буквах на прочитанных фразах",
        "не больше чем у Parakeet + 0,015",
        ("phrase_cer",),
        lambda new, old: new["phrase_cer"] <= old["phrase_cer"] + 0.015 + 1e-9,
    ),
    Threshold(
        4,
        "Ошибки в словах на репликах из истории",
        "не больше чем у Parakeet + 2",
        ("history_errors",),
        lambda new, old: new["history_errors"] <= old["history_errors"] + 2,
    ),
    Threshold(
        5,
        "Потерянная речь",
        "0 случаев",
        ("lost",),
        lambda new, old: new["lost"] == 0,
    ),
    Threshold(
        6,
        "Имя «Приней» принято агентом",
        "не реже, чем у Parakeet",
        ("names",),
        lambda new, old: new["names"] >= old["names"],
    ),
    Threshold(
        7,
        "Слово «Хермес» написано верно",
        "не реже, чем у Parakeet",
        ("hermes",),
        lambda new, old: new["hermes"] >= old["hermes"],
    ),
    Threshold(
        8,
        "Имена там, где их не говорили: случаев / прощено на спорных местах",
        "0 случаев",
        ("false_names", "excused_names"),
        lambda new, old: new["false_names"] == 0,
    ),
    Threshold(
        9,
        "Английские термины латиницей",
        "не больше чем на 2 фразы из 20 хуже Parakeet",
        ("terms",),
        lambda new, old: new["terms"] >= old["terms"] - 2,
    ),
    Threshold(
        10,
        "Знак вопроса: верных / ложных",
        "верных — не больше чем на 1 меньше, ложных — не больше, чем у Parakeet",
        ("questions", "false_questions"),
        lambda new, old: (
            new["questions"] >= old["questions"] - 1
            and new["false_questions"] <= old["false_questions"]
        ),
    ),
    Threshold(
        11,
        "Искусственный шум и тишина",
        "0 непустых ответов из 5",
        ("noise",),
        lambda new, old: new["noise"] == 0,
    ),
    Threshold(
        12,
        "Время ответа на прочитанных фразах, с: p50 / p95",
        "p50 до 0,30, p95 до 0,45",
        ("time_p50", "time_p95"),
        lambda new, old: new["time_p50"] <= 0.30 and new["time_p95"] <= 0.45,
    ),
    Threshold(
        13,
        "Память после прогона, МиБ",
        "не больше 500",
        ("rss_mib",),
        lambda new, old: new["rss_mib"] <= 500,
    ),
    Threshold(
        14,
        "Потерянные короткие реплики",
        "не больше, чем у Parakeet",
        ("short_lost",),
        lambda new, old: new["short_lost"] <= old["short_lost"],
        since=2,
    ),
    Threshold(
        15,
        "Ошибки в словах на коротких репликах",
        "не больше чем у Parakeet + 2",
        ("short_errors",),
        lambda new, old: new["short_errors"] <= old["short_errors"] + 2,
        since=2,
    ),
    Threshold(
        16,
        "Расширенный шум, 20 звуков: непустые ответы",
        "не больше, чем у Parakeet",
        ("noise_ext",),
        lambda new, old: new["noise_ext"] <= old["noise_ext"],
        since=2,
    ),
)
INFO = (
    ("Слов в прочитанных фразах", "phrase_words"),
    ("Слов в репликах из истории", "history_words"),
    ("Ошибки в словах на прежних живых записях", "live_errors"),
    ("Слов в прежних живых записях", "live_words"),
    ("Ошибки на прочитанных фразах с нарезкой, как в агенте", "adapter_errors"),
    ("Время ответа к длине записи, медиана", "rtf"),
    ("Скорость на прочитанных фразах: секунд записи за секунду", "speed"),
    ("Секунд процессора на секунду записи, прочитанные фразы", "cpu_per_second"),
    ("Память на старте, МиБ", "rss_start_mib"),
    ("Память после прогона, МиБ", "rss_mib"),
    ("Пик памяти, МиБ", "rss_peak_mib"),
    ("Средняя загрузка машины перед прогоном", "load_average"),
)
NEW_INFO = (
    ("Слов в коротких репликах", "short_words"),
    ("Потерянные короткие реплики, голос a", "short_lost_a"),
    ("Потерянные короткие реплики, голос b", "short_lost_b"),
    ("Лишние имена на новых наборах", "new_false_names"),
)
SAME = ("commit", "files_sha256", "reference_sha256")


@dataclass(frozen=True)
class Clip:
    set: str
    item: str
    reference: str
    keys: list[list[str]]
    question: bool
    name: bool
    hermes: bool


@dataclass
class Answer:
    clip: Clip
    text: str
    seconds: float
    elapsed: float
    adapter: str = ""


def refuse(message: str) -> SystemExit:
    return SystemExit(f"отказ: {message}")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def changes() -> str:
    return git("status", "--porcelain")


def head() -> str:
    return git("rev-parse", "HEAD")


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def audio_path(set_: str, item: str) -> Path:
    folders = {
        "history": RECORDINGS,
        "live": STT_DIR / "live",
        "terms": STT_DIR / "terms",
        "short": STT_DIR / "short",
    }
    return folders.get(set_, STT_DIR) / f"{item}.wav"


def reference_words(text: str) -> list[str]:
    tokens: list[str] = []
    for part in text.split(WILD):
        tokens += [WILD, *fold_numbers(part).split()]
    return tokens[1:]


def align(reference: str, hypothesis: str) -> tuple[int, int, int]:
    left = reference_words(reference)
    right = fold_numbers(hypothesis).split()
    row: list[tuple[int, dict[int, int]]] = [(j, {0: 0}) for j in range(len(right) + 1)]
    for word in left:
        previous = row
        row = []
        for j in range(len(right) + 1):
            cost, runs = previous[j]
            if word == WILD:
                steps = [(cost, runs)]
            else:
                dropped = {run + 1: max(best, run + 1) for run, best in runs.items()}
                steps = [(cost + 1, dropped)]
            if j:
                cost, runs = previous[j - 1]
                wrong = word not in (WILD, right[j - 1])
                steps.append((cost + wrong, {0: max(runs.values())}))
                cost, runs = row[j - 1]
                steps.append((cost + 1, {0: max(runs.values())}))
            least = min(cost for cost, _ in steps)
            merged: dict[int, int] = {}
            for cost, runs in steps:
                if cost == least:
                    for run, best in runs.items():
                        merged[run] = max(best, merged.get(run, 0))
            row.append((least, merged))
    errors, runs = row[-1]
    return errors, max(runs.values()), sum(word != WILD for word in left)


def is_lost(answer: Answer) -> bool:
    _, longest, total = align(answer.clip.reference, answer.text)
    return total > 0 and (not normalize(answer.text) or longest >= LOST_WORDS)


def name_counts(text: str, names: Collection[str]) -> tuple[int, int]:
    found = words(text)
    return (
        sum(named(word, names) for word in found),
        sum(word.startswith(HERMES) for word in found),
    )


def extra_names(answer: Answer, names: Collection[str]) -> tuple[int, int]:
    reference = answer.clip.reference
    heard = name_counts(answer.text, names)
    spoken = name_counts(reference, names)
    extra = sum(max(0, a - b) for a, b in zip(heard, spoken, strict=True))
    excused = min(extra, reference.count(WILD))
    return extra - excused, excused


def hermes_words(text: str) -> list[str]:
    return [word for word in normalize(text).split() if word.startswith(HERMES)]


def hermes_found(answer: Answer) -> bool:
    found = normalize(answer.text).split()
    return all(word in found for word in hermes_words(answer.clip.reference))


def complete(answer: Answer) -> bool:
    texts = (answer.text, spell_numbers(answer.text))
    folded = f" {fold_numbers(answer.text)} "
    return all(
        any(key_found(forms, text) for text in texts)
        or any(f" {fold_numbers(form)} " in folded for form in forms)
        for forms in answer.clip.keys
    )


def score(answers: Iterable[Answer], names: Collection[str]) -> Metrics:
    sets: dict[str, list[Answer]] = {
        name: [] for name in ("phrases", "history", "live", "terms", "noise")
    }
    for answer in answers:
        sets[answer.clip.set].append(answer)
    everything = [answer for part in sets.values() for answer in part]
    spoken = [answer for answer in everything if answer.clip.set != "noise"]
    phrases = sets["phrases"]
    errors = {
        name: [align(a.clip.reference, a.text) for a in sets[name]]
        for name in ("phrases", "history", "live")
    }
    times = [answer.elapsed for answer in phrases]
    extra = [extra_names(answer, names) for answer in everything]
    return {
        "phrases_complete": sum(complete(a) for a in phrases),
        "phrase_errors": sum(row[0] for row in errors["phrases"]),
        "phrase_words": sum(row[2] for row in errors["phrases"]),
        "phrase_cer": statistics.mean(cer(a.clip.reference, a.text) for a in phrases),
        "history_errors": sum(row[0] for row in errors["history"]),
        "history_words": sum(row[2] for row in errors["history"]),
        "live_errors": sum(row[0] for row in errors["live"]),
        "live_words": sum(row[2] for row in errors["live"]),
        "adapter_errors": sum(align(a.clip.reference, a.adapter)[0] for a in phrases),
        "lost": sum(is_lost(a) for a in spoken),
        "names": sum(
            a.clip.name and any(named(word, names) for word in words(a.text))
            for a in spoken
        ),
        "hermes": sum(a.clip.hermes and hermes_found(a) for a in spoken),
        "false_names": sum(false for false, _ in extra),
        "excused_names": sum(excused for _, excused in extra),
        "terms": sum(complete(a) for a in sets["terms"]),
        "questions": sum(a.clip.question and has_question(a.text) for a in spoken),
        "false_questions": sum(
            not a.clip.question and has_question(a.text) for a in spoken
        ),
        "noise": sum(bool(a.text.strip()) for a in sets["noise"]),
        "time_p50": statistics.median(times),
        "time_p95": p95(times),
        "phrase_seconds": sum(a.seconds for a in phrases),
        "speed": sum(a.seconds for a in phrases) / sum(times),
        "rtf": statistics.median(a.elapsed / a.seconds for a in phrases),
    }


def score_new(answers: Iterable[Answer], names: Collection[str]) -> Metrics:
    everything = list(answers)
    short = [answer for answer in everything if answer.clip.set == "short"]
    noise = [answer for answer in everything if answer.clip.set == "noise-ext"]
    lost = [a.clip.item for a in short if not normalize(a.text)]
    rows = [align(a.clip.reference, a.text) for a in short]
    return {
        "short_lost": len(lost),
        "short_lost_a": sum(item.endswith("-a") for item in lost),
        "short_lost_b": sum(item.endswith("-b") for item in lost),
        "short_errors": sum(row[0] for row in rows),
        "short_words": sum(row[2] for row in rows),
        "noise_ext": sum(bool(a.text.strip()) for a in noise),
        "new_false_names": sum(extra_names(a, names)[0] for a in everything),
    }


def agent_names() -> frozenset[str]:
    return Settings().activation.words()


def family_of(base_url: str) -> str:
    try:
        response = httpx.get(f"{base_url}/models", timeout=5)
        response.raise_for_status()
        entries = response.json()["data"]
    except httpx.HTTPError as exc:
        raise refuse(f"{base_url} не отвечает: {exc}") from None
    for entry in entries:
        if entry["id"] == STT_MODEL:
            return str(entry["family"])
    raise refuse(f"{base_url}: нет модели {STT_MODEL}")


def read_proc(pid_file: Path, name: str) -> str:
    try:
        return Path(f"/proc/{int(pid_file.read_text())}/{name}").read_text()
    except (OSError, ValueError):
        raise refuse(f"{pid_file}: нет живого процесса") from None


def memory_mib(pid_file: Path, field: str) -> int:
    status = read_proc(pid_file, "status")
    match = re.search(rf"^{field}:\s+(\d+) kB$", status, re.MULTILINE)
    if match is None:
        raise refuse(f"{pid_file}: у процесса нет {field}")
    return int(match[1]) // 1024


def cpu_seconds(pid_file: Path) -> float:
    fields = read_proc(pid_file, "stat").rpartition(")")[2].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


async def speak_terms(tts_url: str) -> int:
    tts = make_tts(tts_url, "clone-perf", "ru", model="tts", sample_rate=24000)
    phrases = load_corpus(CORPUS_TERMS)
    for phrase in phrases:
        frame, _, _ = await synthesize(tts, phrase.text)
        write_wav(audio_path("terms", phrase.id), frame)
        print(f"{phrase.id}\t{duration(frame):.2f} с")
    await tts.aclose()
    print(f"озвучено фраз {len(phrases)}")
    return 0


def cmd_terms(args: argparse.Namespace) -> int:
    return asyncio.run(speak_terms(args.tts_url))


def level_speech(frame: rtc.AudioFrame) -> rtc.AudioFrame:
    parts = [array.array("h", bytes(part.data)) for part in split_frames(frame)]
    powers = [sum(sample**2 for sample in part) / len(part) for part in parts]
    loudest = max(powers, default=0)
    if not loudest:
        raise refuse("пустой звук")
    speech = [
        sample
        for part, power in zip(parts, powers, strict=True)
        if power >= loudest / 100
        for sample in part
    ]
    level = math.sqrt(sum(sample**2 for sample in speech) / len(speech))
    gain = min(dbfs(SPEECH_LEVEL) / level, dbfs(PEAK_LEVEL) / peak(frame))
    samples = [round(sample * gain) for part in parts for sample in part]
    return rtc.AudioFrame(
        data=array.array("h", samples).tobytes(),
        sample_rate=frame.sample_rate,
        num_channels=1,
        samples_per_channel=len(samples),
    )


async def speak_short(tts_url: str, model: str, preset: str, voice: str) -> int:
    tts = make_tts(tts_url, preset, "ru", model=model, sample_rate=24000)
    phrases = load_corpus(CORPUS_SHORT)
    for phrase in phrases:
        item = f"{phrase.id}-{voice}"
        frame, _, _ = await synthesize(tts, phrase.text)
        write_wav(audio_path("short", item), level_speech(frame))
        print(f"{item}\t{duration(frame):.2f} с")
    await tts.aclose()
    print(f"озвучено реплик {len(phrases)}")
    return 0


def cmd_short(args: argparse.Namespace) -> int:
    return asyncio.run(speak_short(args.tts_url, args.model, args.preset, args.voice))


def recorded() -> list[tuple[str, str]]:
    index = RECORDINGS / "index.jsonl"
    items: dict[tuple[str, str], None] = {}
    for line in index.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        items[("history", f"{entry['session_id']}/{entry['item_id']}")] = None
    for path in sorted((STT_DIR / "live").glob("*.wav")):
        items[("live", path.stem)] = None
    return [(set_, item) for set_, item in items if audio_path(set_, item).is_file()]


async def ask_reference(base_url: str, items: list[tuple[str, str]]) -> list[list[str]]:
    columns = []
    for model in REFERENCE_MODELS:
        texts = []
        for set_, item in items:
            frame = read_wav(audio_path(set_, item))
            text, _ = await recognize_batch(base_url, frame, model)
            texts.append(text)
        columns.append(texts)
    return [list(texts) for texts in zip(*columns, strict=True)]


def cmd_consensus(args: argparse.Namespace) -> int:
    folder = STT_DIR / "reference"
    draft = folder / "draft.tsv"
    if draft.exists():
        raise refuse(f"{draft} уже есть: правки в нём пропали бы")
    health(args.base_url)
    items = recorded()
    answers = asyncio.run(ask_reference(args.base_url, items))
    write_tsv(
        folder / "consensus.tsv",
        ["set", "item", *REFERENCE_MODELS],
        [[*item, *texts] for item, texts in zip(items, answers, strict=True)],
    )
    rows = []
    for item, texts in zip(items, answers, strict=True):
        agreed = len({fold_numbers(text) for text in texts}) == 1
        rows.append([*item, texts[0] if agreed else "", "", "", ""])
    write_tsv(draft, DRAFT_HEADER, rows)
    agreed_rows = sum(bool(row[2]) for row in rows)
    print(f"записей {len(rows)}, три ответа равны {agreed_rows}; дальше {draft}")
    return 0


def draft_error(row: dict[str, str], names: Collection[str]) -> str:
    if not row["text"].strip():
        return "нет text"
    for flag in ("question", "name", "hermes"):
        if row[flag] not in ("0", "1"):
            return f"{flag} не 0 и не 1"
    if row["name"] == "1" and not any(named(w, names) for w in words(row["text"])):
        return "name=1, но имени в text нет"
    if row["hermes"] == "1" and not hermes_words(row["text"]):
        return "hermes=1, но слова в text нет"
    return ""


def cmd_freeze(args: argparse.Namespace) -> int:
    folder = STT_DIR / "reference"
    if (STT_DIR / "compare").exists():
        raise refuse(f"{STT_DIR / 'compare'} уже есть: эталон после прогона не меняют")
    rows = read_tsv(folder / "draft.tsv")
    names = agent_names()
    problems = [
        f"{row['set']} {row['item']}: {problem}"
        for row in rows
        if (problem := draft_error(row, names))
    ]
    asked = [(row["set"], row["item"]) for row in read_tsv(folder / "consensus.tsv")]
    if [(row["set"], row["item"]) for row in rows] != asked:
        problems.append("строки draft.tsv не совпадают с consensus.tsv")
    if problems:
        raise refuse("\n".join(problems))
    reference = folder / "reference.tsv"
    write_tsv(
        reference, DRAFT_HEADER, [[row[key] for key in DRAFT_HEADER] for row in rows]
    )
    saved = {
        "sha256": digest(reference),
        "frozen_at": now(),
        "rows": len(rows),
        "disputed": sum(row["text"].count(WILD) for row in rows),
    }
    (folder / "reference.json").write_text(json.dumps(saved, indent=2) + "\n")
    print(json.dumps(saved))
    return 0


def frozen() -> dict[str, Any]:
    folder = STT_DIR / "reference"
    if not (folder / "reference.json").is_file():
        raise refuse("эталон не заморожен: stt_compare.py freeze")
    saved: dict[str, Any] = json.loads((folder / "reference.json").read_text())
    if digest(folder / "reference.tsv") != saved["sha256"]:
        raise refuse("sha256 reference.tsv не совпадает с reference.json")
    return saved


def load_clips() -> list[Clip]:
    clips = [
        Clip(set_, p.id, p.text, p.keys, has_question(p.text), False, False)
        for set_, corpus in (("phrases", CORPUS), ("terms", CORPUS_TERMS))
        for p in load_corpus(corpus)
    ]
    saved = [
        Clip(
            row["set"],
            row["item"],
            row["text"],
            [],
            row["question"] == "1",
            row["name"] == "1",
            row["hermes"] == "1",
        )
        for row in read_tsv(STT_DIR / "reference" / "reference.tsv")
    ]
    noise = [
        Clip("noise", name, "", [], False, False, False) for name in synthetic_noise()
    ]
    order = ("phrases", "history", "live", "terms", "noise")
    return sorted([*clips, *saved, *noise], key=lambda clip: order.index(clip.set))


def load_new_clips() -> list[Clip]:
    short = [
        Clip("short", f"{p.id}-{voice}", p.text, p.keys, False, False, False)
        for voice in VOICES
        for p in load_corpus(CORPUS_SHORT)
    ]
    noise = [
        Clip("noise-ext", name, "", [], False, False, False)
        for name in extended_noise()
    ]
    return [*short, *noise]


def load_audio(clips: list[Clip], sums: str = "") -> tuple[list[rtc.AudioFrame], str]:
    noise = synthetic_noise()
    if any(clip.set == "noise-ext" for clip in clips):
        noise |= extended_noise()
    frames = []
    for clip in clips:
        if clip.set in ("noise", "noise-ext"):
            frame = noise[clip.item]
            checksum = hashlib.sha256(bytes(frame.data)).hexdigest()
        else:
            path = audio_path(clip.set, clip.item)
            if not path.is_file():
                raise refuse(f"нет записи {path}")
            frame = read_wav(path)
            checksum = digest(path)
        frames.append(frame)
        sums += f"{checksum}  {clip.set}/{clip.item}\n"
    return frames, hashlib.sha256(sums.encode()).hexdigest()


def load_new_audio(clips: list[Clip]) -> tuple[list[rtc.AudioFrame], str]:
    return load_audio(clips, f"{digest(CORPUS_SHORT)}  corpus\n")


def cmd_freeze_sets(args: argparse.Namespace) -> int:
    path = STT_DIR / "reference" / "sets.json"
    if (STT_DIR / "compare" / "run-2").exists():
        raise refuse("compare/run-2 уже есть: наборы после прогона не меняют")
    if path.exists():
        raise refuse(f"{path} уже есть: наборы заморожены")
    clips = load_new_clips()
    _, sha256 = load_new_audio(clips)
    saved = {"sha256": sha256, "frozen_at": now(), "files": len(clips)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=2) + "\n")
    print(json.dumps(saved))
    return 0


def frozen_sets() -> dict[str, Any]:
    path = STT_DIR / "reference" / "sets.json"
    if not path.is_file():
        raise refuse("новые наборы не заморожены: stt_compare.py freeze-sets")
    saved: dict[str, Any] = json.loads(path.read_text())
    return saved


async def ask_new(
    base_url: str, clips: list[Clip], frames: list[rtc.AudioFrame]
) -> list[Answer]:
    answers = []
    for clip, frame in zip(clips, frames, strict=True):
        text, elapsed = await recognize_batch(base_url, frame, STT_MODEL)
        answers.append(Answer(clip, text, duration(frame), elapsed))
    return answers


async def ask(
    base_url: str, clips: list[Clip], frames: list[rtc.AudioFrame], pid_file: Path
) -> tuple[list[Answer], float]:
    await recognize_batch(base_url, read_wav(FALLBACK_FILE), STT_MODEL)
    answers = []
    before = cpu_seconds(pid_file)
    spent = 0.0
    for clip, frame in zip(clips, frames, strict=True):
        text, elapsed = await recognize_batch(base_url, frame, STT_MODEL)
        answers.append(Answer(clip, text, duration(frame), elapsed))
        if clip.set == "phrases":
            spent = cpu_seconds(pid_file) - before
    vad = load_vad()
    for answer, frame in zip(answers, frames, strict=True):
        if answer.clip.set == "phrases":
            answer.adapter, _ = await recognize_adapter(base_url, frame, vad, STT_MODEL)
    return answers, spent


def save_answers(folder: Path, answers: list[Answer]) -> None:
    sets: dict[str, list[list[str]]] = {}
    for answer in answers:
        errors, longest, _ = align(answer.clip.reference, answer.text)
        sets.setdefault(answer.clip.set, []).append(
            [
                answer.clip.item,
                answer.clip.reference,
                answer.text,
                answer.adapter,
                f"{answer.seconds:.3f}",
                f"{answer.elapsed:.3f}",
                str(errors),
                str(longest),
            ]
        )
    header = [
        "item",
        "reference",
        "text",
        "adapter",
        "seconds",
        "batch_s",
        "errors",
        "longest_gap",
    ]
    for name, rows in sets.items():
        write_tsv(folder / f"{name}.tsv", header, rows)


def cmd_run(args: argparse.Namespace) -> int:
    reference = frozen()
    sets = frozen_sets() if args.run > 1 else None
    if changes():
        raise refuse("есть незакоммиченные изменения")
    folder = STT_DIR / "compare" / f"run-{args.run}" / args.label
    if folder.exists():
        raise refuse(f"{folder} уже есть: нужен новый --run")
    family = family_of(args.base_url)
    if family != FAMILIES[args.label]:
        raise refuse(f"{args.label}: на {args.base_url} отвечает {family}")
    rss_start = memory_mib(args.pid_file, "VmRSS")
    clips = load_clips()
    frames, files_sha256 = load_audio(clips)
    new_clips = load_new_clips() if sets else []
    new_frames, sets_sha256 = load_new_audio(new_clips)
    if sets and sets_sha256 != sets["sha256"]:
        raise refuse("sha256 новых наборов не совпадает с sets.json")
    names = agent_names()
    metrics: Metrics = {
        "label": args.label,
        "family": family,
        "commit": head(),
        "started_at": now(),
        "load_average": os.getloadavg()[0],
        "files": len(clips),
        "files_sha256": files_sha256,
        "reference_sha256": reference["sha256"],
        "rss_start_mib": rss_start,
    }
    if sets:
        metrics["sets_sha256"] = sets_sha256
    folder.mkdir(parents=True)
    answers, spent = asyncio.run(ask(args.base_url, clips, frames, args.pid_file))
    metrics["rss_mib"] = memory_mib(args.pid_file, "VmRSS")
    metrics["rss_peak_mib"] = memory_mib(args.pid_file, "VmHWM")
    new_answers = asyncio.run(ask_new(args.base_url, new_clips, new_frames))
    save_answers(folder, [*answers, *new_answers])
    metrics |= score(answers, names)
    if sets:
        metrics |= score_new(new_answers, names)
    metrics["cpu_seconds"] = spent
    metrics["cpu_per_second"] = spent / metrics["phrase_seconds"]
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"{args.label}: файлов {len(clips)}, {folder / 'metrics.json'}")
    return 0


def rows_of(run: int) -> list[Threshold]:
    return [row for row in THRESHOLDS if row.since <= run]


def info_of(run: int) -> tuple[tuple[str, str], ...]:
    return INFO + NEW_INFO if run > 1 else INFO


def same_of(run: int) -> tuple[str, ...]:
    return (*SAME, "sets_sha256") if run > 1 else SAME


def load_metrics(run: int, label: str) -> Metrics:
    path = STT_DIR / "compare" / f"run-{run}" / label / "metrics.json"
    if not path.is_file():
        raise refuse(f"нет {path}")
    metrics: Metrics = json.loads(path.read_text())
    needed = [key for row in rows_of(run) for key in row.keys]
    needed += [key for _, key in info_of(run)] + [*same_of(run), "started_at", "files"]
    missing = [key for key in needed if metrics.get(key) is None]
    if missing:
        raise refuse(f"{path}: нет {', '.join(missing)}")
    return metrics


def show(metrics: Metrics, keys: tuple[str, ...]) -> str:
    values = [metrics[key] for key in keys]
    return " / ".join(
        f"{value:.3f}".replace(".", ",") if isinstance(value, float) else str(value)
        for value in values
    )


def cmd_report(args: argparse.Namespace) -> int:
    old = load_metrics(args.run, "parakeet")
    new = load_metrics(args.run, "tinyasr")
    reference = frozen()
    for key in same_of(args.run):
        if old[key] != new[key]:
            raise refuse(f"у моделей разный {key}")
    if new["reference_sha256"] != reference["sha256"]:
        raise refuse("прогон сделан на другом эталоне")
    if args.run > 1:
        sets = frozen_sets()
        if new["sets_sha256"] != sets["sha256"]:
            raise refuse("прогон сделан на других новых наборах")
        if new["files_sha256"] != load_metrics(1, "tinyasr")["files_sha256"]:
            raise refuse("прежние файлы не те, что у прогона 1")
    print(f"Прогон {args.run}, коммит {new['commit']}.")
    print(f"Файлов {new['files']}, sha256 набора {new['files_sha256']}.")
    print(
        f"Эталон заморожен {reference['frozen_at']}, sha256 {reference['sha256']},"
        f" спорных мест {reference['disputed']}."
    )
    if args.run > 1:
        print(
            f"Новые наборы заморожены {sets['frozen_at']}, sha256 {sets['sha256']},"
            f" записей и звуков {sets['files']}."
        )
    print(f"Начало: Parakeet {old['started_at']}, TinyASR {new['started_at']}.\n")
    print("| № | Что меряем | TinyASR проходит, если | Parakeet | TinyASR | Итог |")
    print("| --- | --- | --- | --- | --- | --- |")
    failed = []
    for row in rows_of(args.run):
        passed = row.passed(new, old)
        if not passed:
            failed.append(str(row.number))
        print(
            f"| {row.number} | {row.title} | {row.rule} | {show(old, row.keys)}"
            f" | {show(new, row.keys)} | {'да' if passed else 'нет'} |"
        )
    print("\nДля сведения:\n\n| Что | Parakeet | TinyASR |\n| --- | --- | --- |")
    for title, key in info_of(args.run):
        print(f"| {title} | {show(old, (key,))} | {show(new, (key,))} |")
    if failed:
        print(f"\nВывод: не пройден, строки {', '.join(failed)}.")
        return 3
    print("\nВывод: пройден.")
    return 0


COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "terms": cmd_terms,
    "short": cmd_short,
    "consensus": cmd_consensus,
    "freeze": cmd_freeze,
    "freeze-sets": cmd_freeze_sets,
    "run": cmd_run,
    "report": cmd_report,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VOCA-108: TinyASR против Parakeet")
    sub = parser.add_subparsers(dest="command", required=True)
    terms = sub.add_parser("terms")
    terms.add_argument("--tts-url", required=True)
    short = sub.add_parser("short")
    short.add_argument("--tts-url", required=True)
    short.add_argument("--model", required=True)
    short.add_argument("--preset", required=True)
    short.add_argument("--voice", required=True, choices=VOICES)
    consensus = sub.add_parser("consensus")
    consensus.add_argument("--base-url", required=True)
    sub.add_parser("freeze")
    sub.add_parser("freeze-sets")
    run = sub.add_parser("run")
    run.add_argument("--label", required=True, choices=list(FAMILIES))
    run.add_argument("--base-url", required=True)
    run.add_argument("--pid-file", type=Path, required=True)
    run.add_argument("--run", type=int, required=True)
    report = sub.add_parser("report")
    report.add_argument("--run", type=int, required=True)
    return parser


def main() -> int:
    os.umask(0o077)
    args = build_parser().parse_args()
    try:
        return COMMANDS[args.command](args)
    except (APIError, RuntimeError) as exc:
        print(f"ошибка: {exc!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
