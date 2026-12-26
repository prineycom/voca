import asyncio
import collections
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from livekit import rtc
from livekit.agents import llm, stt, utils

from voca.config import RecordingsConfig
from voca.telemetry.jsonl import JsonlLog


@dataclass(frozen=True)
class Segment:
    text: str
    frame: rtc.AudioFrame


@dataclass(frozen=True)
class Turn:
    text: str
    segments: list[Segment]


class Recordings:
    def __init__(
        self, root: Path, max_bytes: int, session_id: str, log: JsonlLog
    ) -> None:
        self.root = root
        self.max_bytes = max_bytes
        self.session_id = session_id
        self.log = log
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.recent: collections.deque[tuple[stt.SpeechData, rtc.AudioFrame]] = (
            collections.deque(maxlen=16)
        )
        self.pending: list[Segment] = []
        self.turn: Turn | None = None

    def heard(self, speech: stt.SpeechData, buffer: utils.AudioBuffer) -> None:
        try:
            self.recent.append((speech, rtc.combine_audio_frames(buffer)))
        except Exception as exc:
            logging.getLogger("voca.recordings").exception("recording failed")
            self.log.write("recording_failed", error=str(exc))

    def passed(self, speech: stt.SpeechData) -> None:
        try:
            for pair in self.recent:
                if pair[0] is speech:
                    self.recent.remove(pair)
                    self.pending.append(Segment(speech.text.strip(), pair[1]))
                    return
        except Exception as exc:
            logging.getLogger("voca.recordings").exception("recording failed")
            self.log.write("recording_failed", error=str(exc))

    def start_turn(self, text: str) -> None:
        try:
            pending, self.pending = self.pending, []
            self.turn = None
            wanted = " ".join(text.split())
            if not wanted:
                return
            for start in range(len(pending) - 1, -1, -1):
                joined = " ".join(" ".join(s.text for s in pending[start:]).split())
                if joined == wanted:
                    self.turn = Turn(text.strip(), pending[start:])
                    return
                if len(joined) >= len(wanted):
                    return
        except Exception as exc:
            logging.getLogger("voca.recordings").exception("recording failed")
            self.log.write("recording_failed", error=str(exc))

    def committed(self, item: llm.ChatItem) -> None:
        item_id = getattr(item, "id", None)
        try:
            if not isinstance(item, llm.ChatMessage) or item.role != "user":
                return
            turn = self.turn
            if turn is None or not (item.text_content or "").strip().endswith(
                turn.text
            ):
                return
            self.turn = None
            frame = rtc.combine_audio_frames([s.frame for s in turn.segments])
            data = frame.to_wav_bytes()
            row = {
                "session_id": self.session_id,
                "item_id": item.id,
                "at": item.created_at,
                "text": item.text_content,
                "segments": [
                    {"text": s.text, "seconds": seconds(s.frame)} for s in turn.segments
                ],
                "sample_rate": frame.sample_rate,
                "seconds": seconds(frame),
            }
            future = asyncio.get_running_loop().run_in_executor(
                self.executor, self._store, item.id, data, row
            )
            future.add_done_callback(lambda done: self._stored(done, item.id))
        except Exception as exc:
            logging.getLogger("voca.recordings").exception("recording failed")
            self.log.write("recording_failed", error=str(exc), item_id=item_id)

    def _stored(self, future: "asyncio.Future[None]", item_id: str) -> None:
        if future.cancelled():
            return
        exc = future.exception()
        if exc is not None:
            self.log.write("recording_failed", error=str(exc), item_id=item_id)

    def _store(self, item_id: str, data: bytes, row: dict[str, Any]) -> None:
        folder = self.root / self.session_id
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = folder / f"{item_id}.wav"
        write_atomic(path, data)
        index = self.root / "index.jsonl"
        fd = os.open(index, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        os.chmod(index, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._prune(keep=path)

    def _prune(self, keep: Path) -> None:
        files = [(path, path.stat()) for path in self.root.glob("*/*.wav")]
        total = sum(stat.st_size for _, stat in files)
        if total <= self.max_bytes:
            return
        for path, stat in sorted(files, key=lambda pair: pair[1].st_mtime):
            if total <= self.max_bytes:
                break
            if path == keep:
                continue
            path.unlink(missing_ok=True)
            total -= stat.st_size
            try:
                path.parent.rmdir()
            except OSError:
                pass

    def close(self) -> None:
        self.executor.shutdown(wait=True)


def seconds(frame: rtc.AudioFrame) -> float:
    return round(frame.samples_per_channel / frame.sample_rate, 3)


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.chmod(tmp, 0o600)
        with os.fdopen(fd, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def open_recordings(
    config: RecordingsConfig, session_id: str, log: JsonlLog
) -> Recordings | None:
    if not config.enabled:
        return None
    return Recordings(config.path, config.max_mb * 1024 * 1024, session_id, log)
