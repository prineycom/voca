import argparse
import asyncio
import contextlib
import json
import os
import sys
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from audio_stand import read_wav
from livekit import rtc
from livekit.agents.types import ATTRIBUTE_AGENT_STATE

DEVICE = "bench108"
RATE = 48000
FRAME_SAMPLES = RATE // 100
QUEUE_MS = 100
POLL_S = 0.1
SETTLE_S = 2.0


class Microphone:
    def __init__(self) -> None:
        self.source = rtc.AudioSource(RATE, 1, queue_size_ms=QUEUE_MS)
        self.frames: deque[bytes] = deque()

    def play(self, path: Path) -> None:
        frame = read_wav(path)
        if frame.sample_rate == RATE:
            data = bytes(frame.data)
        else:
            resampler = rtc.AudioResampler(frame.sample_rate, RATE)
            parts = [*resampler.push(frame), *resampler.flush()]
            data = b"".join(bytes(part.data) for part in parts)
        size = FRAME_SAMPLES * 2
        for start in range(0, len(data), size):
            self.frames.append(data[start : start + size].ljust(size, b"\0"))

    async def run(self) -> None:
        silence = bytes(FRAME_SAMPLES * 2)
        while True:
            data = self.frames.popleft() if self.frames else silence
            await self.source.capture_frame(
                rtc.AudioFrame(
                    data=data,
                    sample_rate=RATE,
                    num_channels=1,
                    samples_per_channel=FRAME_SAMPLES,
                )
            )


def read_events(path: Path, offset: int) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("rb") as file:
        file.seek(offset)
        data = file.read()
    return [json.loads(line) for line in data[: data.rfind(b"\n") + 1].splitlines()]


def agent_state(room: rtc.Room) -> str | None:
    for participant in room.remote_participants.values():
        if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT:
            return participant.attributes.get(ATTRIBUTE_AGENT_STATE)
    return None


async def wait_until(ready: Callable[[], bool], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if ready():
            return True
        await asyncio.sleep(POLL_S)
    return False


async def wait_listening(room: rtc.Room, timeout: float) -> bool:
    since: float | None = None

    def settled() -> bool:
        nonlocal since
        if agent_state(room) != "listening":
            since = None
            return False
        since = since if since is not None else time.monotonic()
        return time.monotonic() - since >= SETTLE_S

    return await wait_until(settled, timeout)


async def play_one(
    room: rtc.Room,
    microphone: Microphone,
    events: Path,
    path: Path,
    timeout: float,
    heard_only: bool,
) -> bool:
    offset = events.stat().st_size if events.exists() else 0

    def rows(kind: str) -> list[dict[str, Any]]:
        return [row for row in read_events(events, offset) if row["kind"] == kind]

    def stt_failed() -> bool:
        return any(row["component"] == "stt" for row in rows("error"))

    def done() -> bool:
        if stt_failed():
            return True
        return bool(rows("user_input_transcribed") and (heard_only or rows("turn")))

    microphone.play(path)
    await wait_until(lambda: not microphone.frames, timeout)
    finished = await wait_until(done, timeout)
    settled = await wait_listening(room, timeout)
    heard = " ".join(row["text"] for row in rows("user_input_transcribed")).strip()
    turns = rows("turn")
    answer = " ".join(row["text"] for row in turns).strip()
    stt_ms = turns[0]["stt_ms"] if turns else None
    e2e_ms = turns[0]["e2e_latency_ms"] if turns else None
    ok = (
        finished
        and settled
        and not stt_failed()
        and bool(heard)
        and (heard_only or bool(answer))
    )
    print(
        path.name,
        "ok" if ok else "FAIL",
        f"text={heard!r}",
        f"answer_chars={len(answer)}",
        f"stt_ms={stt_ms}",
        f"e2e_latency_ms={e2e_ms}",
        sep="\t",
        flush=True,
    )
    return ok


async def run(args: argparse.Namespace) -> int:
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{args.web_url}/api/token", json={"device": DEVICE}
        )
        response.raise_for_status()
    grant = response.json()
    room = rtc.Room()
    await room.connect(grant["url"], grant["token"])
    microphone = Microphone()
    pump = asyncio.create_task(microphone.run())
    try:
        track = rtc.LocalAudioTrack.create_audio_track("microphone", microphone.source)
        await room.local_participant.publish_track(
            track,
            rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE),
        )
        if not await wait_listening(room, args.timeout):
            raise RuntimeError("агент не вошёл в комнату")
        for path in args.wav:
            if not await play_one(
                room, microphone, args.events, path, args.timeout, args.heard_only
            ):
                return 1
        return 0
    finally:
        pump.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await pump
        await room.disconnect()
        await microphone.source.aclose()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--web-url", required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--heard-only", action="store_true")
    parser.add_argument("wav", type=Path, nargs="+")
    return parser


def main() -> int:
    os.umask(0o077)
    args = build_parser().parse_args()
    try:
        return asyncio.run(run(args))
    except (httpx.HTTPError, rtc.ConnectError, RuntimeError) as exc:
        print(f"ошибка: {exc!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
