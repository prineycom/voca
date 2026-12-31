import asyncio
import io
import json
import logging
import os
import threading
import wave
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from numpy.typing import NDArray
from tiny_vanya.text import NothingToPronounce, UnsupportedAccent

from voca.models.control import ModelControl
from voca.models.model import AudioServer
from voca.tts.server import WARM_UP, LoadFailed, create_app

CONFIG: dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 0,
    "ui_management": True,
    "models": [
        {
            "id": "tts",
            "family": "tiny_vanya",
            "path": "/m/f1.onnx",
            "task": "tts",
            "mode": "offline",
            "session_options": {
                "voice": "F1",
                "threads": 4,
                "speed": 1.2,
                "pitch_shift": -0.173,
            },
        }
    ],
}


class FakeSpeaker:
    def __init__(self, errors: Mapping[str, Exception]) -> None:
        self.errors = errors
        self.texts: list[str] = []
        self.options: list[tuple[str, float, float]] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def speak(
        self, text: str, voice: str, speed: float, pitch_shift: float
    ) -> NDArray[np.float32]:
        self.texts.append(text)
        self.options.append((voice, speed, pitch_shift))
        if text != WARM_UP:
            self.started.set()
            self.release.wait(10)
        for part, error in self.errors.items():
            if part in text:
                raise error
        return np.full(2400, 0.5, dtype=np.float32)


class Factory:
    def __init__(self, errors: Mapping[str, Exception] | None = None) -> None:
        self.errors = errors or {}
        self.made: list[FakeSpeaker] = []

    def __call__(self, config: Mapping[str, Any]) -> FakeSpeaker:
        speaker = FakeSpeaker(self.errors)
        self.made.append(speaker)
        return speaker

    def spoken(self) -> list[str]:
        return [text for made in self.made for text in made.texts if text != WARM_UP]


@asynccontextmanager
async def serve(
    factory: Callable[[Mapping[str, Any]], FakeSpeaker],
    config: dict[str, Any] = CONFIG,
) -> AsyncIterator[TestClient[Any, Any]]:
    async with TestClient(TestServer(create_app(config, factory))) as client:
        yield client


async def speak(
    client: TestClient[Any, Any], text: object, **fields: object
) -> tuple[int, str, bytes]:
    body = {"model": "tts", "input": text, "response_format": "pcm", **fields}
    response = await client.post("/v1/audio/speech", json=body)
    return response.status, response.content_type, await response.read()


async def loaded(client: TestClient[Any, Any]) -> bool:
    body = await (await client.get("/v1/models")).json()
    value = body["data"][0]["loaded"]
    assert isinstance(value, bool)
    return value


def test_start_loads_and_warms_up() -> None:
    async def run() -> None:
        factory = Factory()
        async with serve(factory) as client:
            assert await loaded(client)
            (speaker,) = factory.made
            assert speaker.texts == [WARM_UP]

    asyncio.run(run())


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
            assert entry["id"] == "tts"
            assert entry["family"] == "tiny_vanya"
            assert entry["task"] == "tts"
            assert entry["mode"] == "offline"
            assert entry["loaded"] is True
            assert entry["path"] == "/m/f1.onnx"

    asyncio.run(run())


def test_pcm_and_wav() -> None:
    async def run() -> None:
        async with serve(Factory()) as client:
            status, kind, pcm = await speak(client, "Раз. Два.")
            assert (status, kind) == (200, "audio/pcm")
            assert np.frombuffer(pcm, "<i2").tolist() == [16383] * 4800
            status, kind, data = await speak(client, "Раз.", response_format="wav")
            assert (status, kind) == (200, "audio/wav")
            with wave.open(io.BytesIO(data), "rb") as wav:
                assert wav.getframerate() == 24000
                assert wav.getnchannels() == 1
                assert wav.getsampwidth() == 2
                assert wav.getnframes() == 2400
            response = await client.post(
                "/v1/audio/speech", json={"model": "tts", "input": "Раз."}
            )
            assert response.content_type == "audio/wav"

    asyncio.run(run())


def test_request_voice_is_ignored() -> None:
    async def run() -> None:
        factory = Factory()
        async with serve(factory) as client:
            status, _, _ = await speak(
                client, "Раз.", voice="clone-perf", speed=2.0, language="ru"
            )
            assert status == 200
        assert factory.made[0].options == [("F1", 1.2, -0.173)] * 2

    asyncio.run(run())


def test_plus_is_spoken() -> None:
    async def run() -> None:
        factory = Factory()
        async with serve(factory) as client:
            for text in ("На улице +7 градусов.", "Языки C++ и C#."):
                assert (await speak(client, text))[0] == 200
        assert factory.spoken() == [
            "На улице плюс 7 градусов.",
            "Языки C плюс плюс и C#.",
        ]

    asyncio.run(run())


def test_bad_accent_is_retried_without_marks() -> None:
    async def run() -> None:
        factory = Factory({"\u0301": UnsupportedAccent("слово")})
        async with serve(factory) as client:
            status, _, pcm = await speak(client, "Кто\u0301-то при\u0301шел.")
            assert (status, len(pcm)) == (200, 4800)
        assert factory.spoken() == ["Кто\u0301-то при\u0301шел.", "Кто-то пришел."]

    asyncio.run(run())


def test_hyphens_are_the_last_retry() -> None:
    async def run() -> None:
        factory = Factory({"-": UnsupportedAccent("слово")})
        async with serve(factory) as client:
            assert (await speak(client, "По-ру\u0301сски-то."))[0] == 200
            assert (await speak(client, "По-русски-то."))[0] == 200
        assert factory.spoken() == [
            "По-ру\u0301сски-то.",
            "По-русски-то.",
            "По русски то.",
            "По-русски-то.",
            "По русски то.",
        ]

    asyncio.run(run())


def test_nothing_to_pronounce_is_short_silence() -> None:
    async def run() -> None:
        factory = Factory({"你好": NothingToPronounce("нет слов")})
        async with serve(factory) as client:
            for text in ("…", "你好", ""):
                assert await speak(client, text) == (200, "audio/pcm", bytes(9600))
            assert len((await speak(client, "你好. Привет."))[2]) == 4800

    asyncio.run(run())


def test_bad_requests() -> None:
    async def run() -> None:
        factory = Factory()
        async with serve(factory) as client:
            for path in (
                "/v1/audio/speech",
                "/v1/models/load",
                "/v1/tasks/unload_models",
            ):
                assert (await client.post(path, data=b"{")).status == 400
                assert (await client.post(path, json=[])).status == 400
            assert (await speak(client, 7))[0] == 400
            assert (await speak(client, "Раз.", response_format="mp3"))[0] == 400
            assert (await speak(client, "Раз.", model="asr"))[0] == 404
            load = await client.post("/v1/models/load", json={"id": "asr"})
            assert load.status == 404
        assert factory.spoken() == []

    asyncio.run(run())


@pytest.mark.parametrize(
    "error",
    [
        ValueError("нет фонем в словаре: секрет"),
        RuntimeError("секрет"),
        UnsupportedAccent("секрет"),
    ],
)
def test_errors_and_logs_hide_the_text(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    async def run() -> None:
        async with serve(Factory({"секрет": error})) as client:
            status, _, body = await speak(client, "Это секрет.")
            assert status == 500
            assert json.loads(body)["error"]["message"] == "speech synthesis failed"
            assert (await speak(client, "Это пароль."))[0] == 200

    with caplog.at_level(logging.DEBUG):
        asyncio.run(run())
    assert type(error).__name__ in caplog.text
    assert "speech chars=11 pieces=1 audio_ms=100 took_ms=" in caplog.text
    assert "секрет" not in caplog.text
    assert "пароль" not in caplog.text


def test_dropped_client_stops_the_rest() -> None:
    async def run() -> None:
        factory = Factory()
        async with serve(factory) as client:
            speaker = factory.made[0]
            speaker.release.clear()
            dropped = asyncio.create_task(speak(client, "Раз. Два. Три."))
            try:
                assert await asyncio.to_thread(speaker.started.wait, 5)
                dropped.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await dropped
                await asyncio.sleep(0.1)
            finally:
                speaker.release.set()
            assert (await asyncio.wait_for(speak(client, "Новый."), 5))[0] == 200
        assert factory.spoken() == ["Раз.", "Новый."]

    asyncio.run(run())


def test_reload_on_request() -> None:
    async def run() -> None:
        factory = Factory()
        async with serve(factory) as client:
            unload = await client.post(
                "/v1/tasks/unload_models", json={"model_ids": ["tts"]}
            )
            assert unload.status == 200
            assert not await loaded(client)
            assert (await speak(client, "Раз."))[0] == 200
            assert await loaded(client)
        assert [made.texts for made in factory.made] == [[WARM_UP], [WARM_UP, "Раз."]]

    asyncio.run(run())


def test_unload_answer() -> None:
    async def run() -> None:
        async with serve(Factory()) as client:
            answers = []
            for _ in range(2):
                response = await client.post(
                    "/v1/tasks/unload_models", json={"model_ids": ["tts", "asr"]}
                )
                answers.append(await response.json())
            assert answers == [
                {"unloaded": ["tts"], "not_found": ["asr"]},
                {"unloaded": [], "not_found": ["asr"]},
            ]

    asyncio.run(run())


def test_management_off_403() -> None:
    async def run() -> None:
        async with serve(Factory(), {**CONFIG, "ui_management": False}) as client:
            response = await client.post("/v1/models/load", json={"id": "tts"})
            assert response.status == 403

    asyncio.run(run())


def test_load_failure_stops_start() -> None:
    def broken(config: Mapping[str, Any]) -> FakeSpeaker:
        raise RuntimeError("нет модели")

    async def run() -> None:
        async with serve(broken):
            pass

    with pytest.raises(LoadFailed, match="нет модели"):
        asyncio.run(run())


def test_load_failure_500() -> None:
    async def run() -> None:
        factory = Factory()
        async with serve(factory) as client:
            await client.post("/v1/tasks/unload_models", json={"model_ids": ["tts"]})
            factory.errors = {WARM_UP: RuntimeError("модель повреждена")}
            response = await client.post("/v1/models/load", json={"id": "tts"})
            assert response.status == 500
            assert (await response.json())["error"]["message"] == "модель повреждена"
            assert not await loaded(client)

    asyncio.run(run())


def test_model_control_contract(tmp_path: Path) -> None:
    async def no_gpu(argv: object) -> tuple[int, str]:
        return 127, ""

    async def run() -> None:
        config = tmp_path / ".local" / "server-tts.json"
        (tmp_path / ".local" / "run").mkdir(parents=True)
        config.write_text(json.dumps(CONFIG))
        (tmp_path / ".local" / "run" / "tts.pid").write_text(str(os.getpid()))
        factory = Factory()
        async with serve(factory) as client:
            control = ModelControl(
                root=tmp_path,
                llm_url="http://127.0.0.1:9",
                decision_url="http://127.0.0.1:9",
                audio={"tts": AudioServer(str(client.make_url("/v1")), "tts", config)},
                run=no_gpu,
            )
            (state,) = await control.status(["tts"])
            assert state.loaded
            assert state.pid == os.getpid()
            (state,) = await control.unload(["tts"])
            assert not state.loaded
            (state,) = await control.load(["tts"])
            assert state.loaded
        assert len(factory.made) == 2

    asyncio.run(run())
