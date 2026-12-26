import asyncio
import json
import stat
import wave
from pathlib import Path

from livekit import rtc
from livekit.agents import llm, stt

from voca.config import RecordingsConfig
from voca.session.recordings import Recordings, open_recordings
from voca.telemetry.jsonl import JsonlLog

SESSION = "s1"


def frame(n: int, value: int = 1) -> rtc.AudioFrame:
    data = value.to_bytes(2, "little", signed=True) * n
    return rtc.AudioFrame(
        data=data, sample_rate=24000, num_channels=1, samples_per_channel=n
    )


def speech(text: str) -> stt.SpeechData:
    return stt.SpeechData(language="ru", text=text)


def make(tmp_path: Path, max_bytes: int = 1 << 30) -> tuple[Recordings, JsonlLog]:
    log = JsonlLog(tmp_path / "events.jsonl", session="t")
    return Recordings(tmp_path / "r", max_bytes, SESSION, log), log


def say(recs: Recordings, text: str, *parts: tuple[str, rtc.AudioFrame]) -> None:
    for part, audio in parts:
        data = speech(part)
        recs.heard(data, audio)
        recs.passed(data)
    recs.start_turn(text)


def user(text: str) -> llm.ChatMessage:
    return llm.ChatMessage(role="user", content=[text])


def rows(tmp_path: Path) -> list[dict[str, object]]:
    path = tmp_path / "r" / "index.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def wavs(tmp_path: Path) -> list[Path]:
    return sorted((tmp_path / "r").glob("*/*.wav"))


def events(tmp_path: Path) -> list[dict[str, object]]:
    path = tmp_path / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


async def settle(recs: Recordings) -> None:
    recs.close()
    for _ in range(3):
        await asyncio.sleep(0)


def test_passed_maps_speech_to_buffer(tmp_path: Path) -> None:
    async def main() -> None:
        recs, _ = make(tmp_path)
        a, b = speech("а"), speech("б")
        fa, fb = frame(10, 1), frame(20, 2)
        recs.heard(a, fa)
        recs.heard(b, fb)
        recs.passed(b)
        assert [s.frame.data.tobytes() for s in recs.pending] == [fb.data.tobytes()]
        assert [s.text for s in recs.pending] == ["б"]
        recs.passed(speech("а"))
        assert len(recs.pending) == 1
        await settle(recs)

    asyncio.run(main())


def test_committed_turn_saved(tmp_path: Path) -> None:
    async def main() -> None:
        recs, _ = make(tmp_path)
        f1, f2 = frame(2400, 3), frame(4800, 4)
        say(recs, "Привет как дела", ("Привет", f1), ("как дела", f2))
        message = user("Привет как дела")
        recs.committed(message)
        await settle(recs)
        path = tmp_path / "r" / SESSION / f"{message.id}.wav"
        with wave.open(str(path), "rb") as wav:
            assert wav.getframerate() == 24000
            assert wav.getnchannels() == 1
            assert wav.getsampwidth() == 2
            assert wav.getnframes() == 7200
            assert wav.readframes(7200) == f1.data.tobytes() + f2.data.tobytes()
        [row] = rows(tmp_path)
        assert row == {
            "session_id": SESSION,
            "item_id": message.id,
            "at": message.created_at,
            "text": "Привет как дела",
            "segments": [
                {"text": "Привет", "seconds": 0.1},
                {"text": "как дела", "seconds": 0.2},
            ],
            "sample_rate": 24000,
            "seconds": 0.3,
        }
        root = tmp_path / "r"
        assert stat.S_IMODE(root.stat().st_mode) == 0o700
        assert stat.S_IMODE((root / SESSION).stat().st_mode) == 0o700
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE((root / "index.jsonl").stat().st_mode) == 0o600

    asyncio.run(main())


def test_preemptive_message_saved(tmp_path: Path) -> None:
    async def main() -> None:
        recs, _ = make(tmp_path)
        say(recs, "Привет", ("Привет", frame(100)))
        other = user("Привет")
        recs.committed(other)
        say(recs, "какая погода", ("какая погода", frame(200)))
        glued = user("Слушай какая погода")
        recs.committed(glued)
        await settle(recs)
        assert [p.name for p in wavs(tmp_path)] == sorted(
            [f"{other.id}.wav", f"{glued.id}.wav"]
        )
        saved = rows(tmp_path)
        assert [r["item_id"] for r in saved] == [other.id, glued.id]
        assert saved[1]["text"] == "Слушай какая погода"

    asyncio.run(main())


def test_turn_without_commit_dropped(tmp_path: Path) -> None:
    async def main() -> None:
        recs, _ = make(tmp_path)
        say(recs, "Отключись", ("Отключись", frame(100, 5)))
        fb = frame(200, 6)
        say(recs, "Привет", ("Привет", fb))
        recs.committed(llm.ChatMessage(role="assistant", content=["Привет"]))
        recs.committed(user("Пока"))
        assert wavs(tmp_path) == []
        message = user("Привет")
        recs.committed(message)
        await settle(recs)
        [path] = wavs(tmp_path)
        assert path.name == f"{message.id}.wav"
        with wave.open(str(path), "rb") as wav:
            assert wav.readframes(wav.getnframes()) == fb.data.tobytes()
        assert len(rows(tmp_path)) == 1

    asyncio.run(main())


def test_turn_keeps_only_matching_segments(tmp_path: Path) -> None:
    async def main() -> None:
        recs, _ = make(tmp_path)
        for part, value in (("Отключись", 1), ("Привет", 2), ("как  дела", 3)):
            data = speech(part)
            recs.heard(data, frame(10, value))
            recs.passed(data)
        recs.start_turn(" Привет как дела ")
        assert recs.turn is not None
        assert [s.text for s in recs.turn.segments] == ["Привет", "как  дела"]
        message = user("Привет как дела")
        recs.committed(message)
        leftover = speech("Отключись")
        recs.heard(leftover, frame(10, 4))
        recs.passed(leftover)
        recs.start_turn("Пока")
        assert recs.turn is None
        assert recs.pending == []
        await settle(recs)
        [path] = wavs(tmp_path)
        with wave.open(str(path), "rb") as wav:
            assert wav.readframes(wav.getnframes()) == (
                frame(10, 2).data.tobytes() + frame(10, 3).data.tobytes()
            )

    asyncio.run(main())


def test_cap_prunes_oldest(tmp_path: Path) -> None:
    async def main() -> None:
        size = len(frame(1000).to_wav_bytes())
        recs, _ = make(tmp_path, max_bytes=size + 10)
        messages = []
        for text in ("раз", "два", "три"):
            say(recs, text, (text, frame(1000)))
            message = user(text)
            messages.append(message)
            recs.committed(message)
            await asyncio.sleep(0.02)
        await settle(recs)
        assert [p.name for p in wavs(tmp_path)] == [f"{messages[2].id}.wav"]
        assert len(rows(tmp_path)) == 3

    asyncio.run(main())


def test_disabled_writes_nothing(tmp_path: Path) -> None:
    log = JsonlLog(tmp_path / "events.jsonl", session="t")
    config = RecordingsConfig(enabled=False, path=tmp_path / "r")
    assert open_recordings(config, SESSION, log) is None
    assert not (tmp_path / "r").exists()
    enabled = open_recordings(RecordingsConfig(path=tmp_path / "r"), SESSION, log)
    assert enabled is not None
    assert enabled.max_bytes == 2048 * 1024 * 1024
    assert not (tmp_path / "r").exists()
    enabled.close()


def test_write_error_logged(tmp_path: Path) -> None:
    async def main() -> None:
        (tmp_path / "r").write_text("not a folder")
        recs, log = make(tmp_path)
        say(recs, "секретная фраза", ("секретная фраза", frame(100)))
        message = user("секретная фраза")
        recs.committed(message)
        await settle(recs)
        log.close()
        [row] = [e for e in events(tmp_path) if e["kind"] == "recording_failed"]
        assert row["error"]
        assert row["item_id"] == message.id
        assert "text" not in row
        assert "секретная" not in json.dumps(row, ensure_ascii=False)

    asyncio.run(main())
