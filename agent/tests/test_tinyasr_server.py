import asyncio
import gzip
import io
import json
import os
import threading
import wave
from array import array
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer

from voca.models.control import ModelControl
from voca.models.model import AudioServer
from voca.stt import tinyasr
from voca.stt.server import create_app
from voca.stt.tinyasr import TinyASR, TinyASRError, join_words

CONFIG: dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 0,
    "threads": 6,
    "ui_management": True,
    "library": "/a/libtinyasr.so",
    "vad_path": "/m/silero_vad.onnx.gz",
    "models": [
        {
            "id": "asr",
            "family": "tinyasr",
            "path": "/m/en-ru-uk.tzf.gz",
            "task": "asr",
            "mode": "offline",
            "session_options": {"language": "ru"},
        }
    ],
}


class FakeRecognizer:
    def __init__(self) -> None:
        self.heard: list[array[float]] = []
        self.closed = False
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def transcribe(self, pcm: array[float]) -> str:
        self.heard.append(pcm)
        self.started.set()
        self.release.wait(10)
        return "Проверка связи."

    def close(self) -> None:
        self.closed = True


class Factory:
    def __init__(self) -> None:
        self.made: list[FakeRecognizer] = []

    def __call__(self, config: Mapping[str, Any]) -> FakeRecognizer:
        recognizer = FakeRecognizer()
        self.made.append(recognizer)
        return recognizer


@asynccontextmanager
async def serve(
    factory: Callable[[Mapping[str, Any]], FakeRecognizer],
    config: dict[str, Any] = CONFIG,
) -> AsyncIterator[TestClient[Any, Any]]:
    async with TestClient(TestServer(create_app(config, factory))) as client:
        yield client


def wav_bytes(seconds: float, rate: int = 16000, width: int = 2, ch: int = 1) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(ch)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x10"[-width:] * (int(rate * seconds) * ch))
    return out.getvalue()


def form(audio: bytes, model: str = "asr") -> FormData:
    data = FormData()
    data.add_field("file", audio, filename="file.wav", content_type="audio/wav")
    data.add_field("model", model)
    data.add_field("language", "ru")
    data.add_field("response_format", "json")
    return data


async def transcribe(client: TestClient[Any, Any], audio: bytes) -> tuple[int, Any]:
    response = await client.post("/v1/audio/transcriptions", data=form(audio))
    return response.status, await response.json()


async def loaded(client: TestClient[Any, Any]) -> bool:
    body = await (await client.get("/v1/models")).json()
    value = body["data"][0]["loaded"]
    assert isinstance(value, bool)
    return value


def test_join_words() -> None:
    words = [
        {"text": "Привет,", "start": 0.1, "end": 0.4},
        {"text": "мир", "start": 0.5, "end": 0.8},
        {"text": "!", "start": 0.8, "end": 0.8, "join": True},
    ]
    assert join_words(words) == "Привет, мир!"
    assert join_words([]) == ""


OPTIONS: dict[str, Any] = {
    "language": "ru",
    "beam": 4,
    "empty_retry_beam": 1,
    "lead_silence_s": 0.5,
    "context": "",
    "context_score": 0,
}


class FakeLibrary:
    def __init__(self, texts: dict[int, list[str]]) -> None:
        self.texts = texts
        self.beams: list[int] = []
        self.contexts: list[tuple[object, ...]] = []
        self.heard: list[list[float]] = []
        self.finished: list[int] = []
        self.freed: list[int] = []
        self.pieces: list[bytes] = []

    def tinyasr_version(self) -> int:
        return 10

    def tinyasr_load(self, *args: object) -> int:
        return 7

    def tinyasr_set_threads(self, model: int, threads: int) -> None:
        pass

    def tinyasr_file_new(
        self, model: int, language: bytes, beam: int, error: object, size: int
    ) -> int:
        self.beams.append(beam)
        words = [{"text": text} for text in self.texts[beam]]
        self.pieces = [json.dumps(words).encode()]
        return len(self.beams)

    def tinyasr_file_set_context(self, file: int, *args: object) -> None:
        self.contexts.append(args)

    def tinyasr_file_push(self, file: int, samples: Any, count: int) -> None:
        self.heard.append(list(samples[:count]))

    def tinyasr_file_finish(self, file: int) -> None:
        self.finished.append(file)

    def tinyasr_file_next(self, file: int) -> bytes | None:
        return self.pieces.pop() if self.pieces else None

    def tinyasr_file_free(self, file: int) -> None:
        self.freed.append(file)


def recognize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    library: FakeLibrary,
    **options: Any,
) -> str:
    monkeypatch.setattr(tinyasr, "open_library", lambda path: library)
    packed = tmp_path / "model.gz"
    packed.write_bytes(gzip.compress(b"model"))
    recognizer = TinyASR(packed, packed, packed, 6, OPTIONS | options)
    return recognizer.transcribe(array("f", [0.25, -0.5]))


def test_empty_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    library = FakeLibrary({4: [], 1: ["Проверка", "связи."]})
    assert recognize(tmp_path, monkeypatch, library, context="Приней") == (
        "Проверка связи."
    )
    assert library.beams == [4, 1]
    assert library.contexts == [(None, "Приней".encode(), None, 0.0)] * 2
    assert library.heard == [[0.0] * 8000 + [0.25, -0.5]] * 2
    assert library.finished == library.freed == [1, 2]


def test_empty_retry_not_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = FakeLibrary({4: ["Да."], 1: ["Нет."]})
    assert recognize(tmp_path, monkeypatch, library) == "Да."
    assert library.beams == [4]
    assert library.freed == [1]


def test_empty_retry_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    library = FakeLibrary({4: [], 1: ["Нет."]})
    assert recognize(tmp_path, monkeypatch, library, empty_retry_beam=0) == ""
    assert library.beams == [4]


def test_empty_retry_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    library = FakeLibrary({4: [], 1: []})
    assert recognize(tmp_path, monkeypatch, library) == ""
    assert library.beams == [4, 1]
    assert library.freed == [1, 2]


def test_close_returns_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int]] = []
    library = SimpleNamespace(
        tinyasr_version=lambda: 10,
        tinyasr_load=lambda *args: 7,
        tinyasr_set_threads=lambda model, threads: None,
        tinyasr_free=lambda model: calls.append(("free", model)),
    )
    monkeypatch.setattr(tinyasr, "open_library", lambda path: library)
    packed = tmp_path / "model.gz"
    packed.write_bytes(gzip.compress(b"model"))
    glibc = SimpleNamespace(malloc_trim=lambda pad: calls.append(("trim", pad)))
    for libc in (glibc, SimpleNamespace()):
        monkeypatch.setattr(tinyasr.ctypes, "CDLL", lambda name, libc=libc: libc)
        TinyASR(packed, packed, packed, 6, OPTIONS).close()
    assert calls == [("free", 7), ("trim", 0), ("free", 7)]


def test_health_and_models() -> None:
    async def run() -> None:
        async with serve(Factory()) as client:
            health = await client.get("/health")
            assert health.status == 200
            body = await health.json()
            assert (body["status"], body["backend"], body["models"]) == ("ok", "cpu", 1)
            models = await (await client.get("/v1/models")).json()
            assert models["object"] == "list"
            (entry,) = models["data"]
            assert entry["id"] == "asr"
            assert entry["family"] == "tinyasr"
            assert entry["task"] == "asr"
            assert entry["mode"] == "offline"
            assert entry["loaded"] is True
            assert entry["path"] == "/m/en-ru-uk.tzf.gz"

    asyncio.run(run())


def test_transcription_resamples_24k() -> None:
    async def run() -> None:
        factory = Factory()
        async with serve(factory) as client:
            for rate in (24000, 16000):
                assert await transcribe(client, wav_bytes(1.0, rate)) == (
                    200,
                    {"text": "Проверка связи."},
                )
        resampled, direct = factory.made[0].heard
        assert abs(len(resampled) - 16000) <= 16
        assert resampled[8000] == pytest.approx(4096 / 32768, abs=0.001)
        assert len(direct) == 16000
        assert direct[0] == 4096 / 32768

    asyncio.run(run())


def test_body_over_1_mib() -> None:
    async def run() -> None:
        factory = Factory()
        audio = wav_bytes(60.0)
        assert len(audio) > 1024 * 1024
        async with serve(factory) as client:
            status, _ = await transcribe(client, audio)
        assert status == 200
        assert len(factory.made[0].heard[0]) == 60 * 16000

    asyncio.run(run())


def test_unknown_model_404() -> None:
    async def run() -> None:
        factory = Factory()
        async with serve(factory) as client:
            load = await client.post("/v1/models/load", json={"id": "tts"})
            assert load.status == 404
            speech = await client.post(
                "/v1/audio/transcriptions", data=form(wav_bytes(0.1), "tts")
            )
            assert speech.status == 404
        assert factory.made[0].heard == []

    asyncio.run(run())


def test_bad_requests_400() -> None:
    async def run() -> None:
        async with serve(Factory()) as client:
            for path in ("/v1/models/load", "/v1/tasks/unload_models"):
                assert (await client.post(path, data=b"{")).status == 400
                assert (await client.post(path, json=[])).status == 400
            no_file = FormData()
            no_file.add_field("model", "asr")
            response = await client.post("/v1/audio/transcriptions", data=no_file)
            assert response.status == 400

    asyncio.run(run())


def test_not_pcm16_400() -> None:
    async def run() -> None:
        factory = Factory()
        async with serve(factory) as client:
            for audio in (
                wav_bytes(0.1, width=1),
                wav_bytes(0.1, ch=2),
                b"not a wav file",
                b"",
            ):
                status, body = await transcribe(client, audio)
                assert status == 400
                assert body["error"]["message"]
        assert factory.made[0].heard == []

    asyncio.run(run())


def test_health_while_busy() -> None:
    async def run() -> None:
        factory = Factory()
        async with serve(factory) as client:
            recognizer = factory.made[0]
            recognizer.release.clear()
            busy = asyncio.create_task(transcribe(client, wav_bytes(0.1)))
            try:
                assert await asyncio.to_thread(recognizer.started.wait, 5)
                health = await asyncio.wait_for(client.get("/health"), 2)
                assert health.status == 200
                assert await asyncio.wait_for(loaded(client), 2)
                assert not busy.done()
            finally:
                recognizer.release.set()
            assert (await busy)[0] == 200

    asyncio.run(run())


def test_reload_on_request() -> None:
    async def run() -> None:
        factory = Factory()
        async with serve(factory) as client:
            unload = await client.post(
                "/v1/tasks/unload_models", json={"model_ids": ["asr", "tts"]}
            )
            assert unload.status == 200
            assert await unload.json() == {"unloaded": ["asr"], "not_found": ["tts"]}
            assert factory.made[0].closed
            assert not await loaded(client)
            assert (await transcribe(client, wav_bytes(0.1)))[0] == 200
            assert await loaded(client)
            assert len(factory.made) == 2
            assert len(factory.made[1].heard) == 1
        assert factory.made[1].closed

    asyncio.run(run())


def test_management_off_403() -> None:
    async def run() -> None:
        async with serve(Factory(), {**CONFIG, "ui_management": False}) as client:
            response = await client.post("/v1/models/load", json={"id": "asr"})
            assert response.status == 403

    asyncio.run(run())


def test_load_failure_stops_start() -> None:
    def broken(config: Mapping[str, Any]) -> FakeRecognizer:
        raise TinyASRError("нет модели")

    async def run() -> None:
        async with serve(broken):
            pass

    with pytest.raises(TinyASRError, match="нет модели"):
        asyncio.run(run())


def test_model_control_contract(tmp_path: Path) -> None:
    async def no_gpu(argv: object) -> tuple[int, str]:
        return 127, ""

    async def run() -> None:
        config = tmp_path / ".local" / "server.json"
        (tmp_path / ".local" / "run").mkdir(parents=True)
        config.write_text(json.dumps(CONFIG))
        (tmp_path / ".local" / "run" / "audio.pid").write_text(str(os.getpid()))
        factory = Factory()
        async with serve(factory) as client:
            control = ModelControl(
                root=tmp_path,
                llm_url="http://127.0.0.1:9",
                decision_url="http://127.0.0.1:9",
                audio={
                    "asr": AudioServer(str(client.make_url("/v1")), "audio", config)
                },
                run=no_gpu,
            )
            (state,) = await control.status(["asr"])
            assert state.loaded
            assert state.pid == os.getpid()
            (state,) = await control.unload(["asr"])
            assert not state.loaded
            (state,) = await control.load(["asr"])
            assert state.loaded
        assert len(factory.made) == 2

    asyncio.run(run())
