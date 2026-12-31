import argparse
import asyncio
import ctypes
import gc
import io
import json
import logging
import sys
import warnings
import wave
from collections.abc import AsyncIterator, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import numpy as np
from aiohttp import web
from numpy.typing import NDArray
from tiny_vanya.onnx_infer import Speech
from tiny_vanya.segments import utterances
from tiny_vanya.text import (
    NothingToPronounce,
    UnresolvedAccentWarning,
    UnsupportedAccent,
)

SAMPLE_RATE = 24000
MAX_BODY = 1024 * 1024
WARM_UP = "Проверка связи, hello."
STRESS = "\u0301"
SILENCE = bytes(SAMPLE_RATE // 5 * 2)
Config = Mapping[str, Any]

log = logging.getLogger(__name__)


class Speaker(Protocol):
    def speak(
        self, text: str, voice: str, speed: float, pitch_shift: float
    ) -> NDArray[np.float32]: ...


class LoadFailed(Exception):
    pass


class SpeechFailed(Exception):
    pass


def tiny_vanya_speaker(config: Config) -> Speaker:
    warnings.filterwarnings("ignore", category=UnresolvedAccentWarning)
    entry = config["models"][0]
    speaker: Speaker = Speech(Path(entry["path"]), entry["session_options"]["threads"])
    return speaker


def wav_bytes(pcm: bytes) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm)
    return out.getvalue()


class Engine:
    def __init__(
        self, config: Config, speaker_factory: Callable[[Config], Speaker]
    ) -> None:
        self.config = config
        self.factory = speaker_factory
        self.speaker: Speaker | None = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")

    async def run[T](self, call: Callable[[], T]) -> T:
        return await asyncio.get_running_loop().run_in_executor(self.executor, call)

    def synthesize(self, speaker: Speaker, text: str) -> NDArray[np.float32]:
        options = self.config["models"][0]["session_options"]
        return speaker.speak(
            text, options["voice"], options["speed"], options["pitch_shift"]
        )

    def load(self) -> Speaker:
        if self.speaker is None:
            try:
                speaker = self.factory(self.config)
                self.synthesize(speaker, WARM_UP)
            except Exception as error:
                raise LoadFailed(str(error)) from error
            self.speaker = speaker
        return self.speaker

    def unload(self) -> bool:
        if self.speaker is None:
            return False
        self.speaker = None
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
        return True

    def speak(self, piece: str) -> bytes:
        try:
            return self.pronounce(self.load(), piece)
        except Exception as error:
            raise SpeechFailed(type(error).__name__) from error

    def pronounce(self, speaker: Speaker, piece: str) -> bytes:
        plain = piece.replace(STRESS, "")
        for text in dict.fromkeys((piece, plain, plain.replace("-", " "))):
            try:
                samples = self.synthesize(speaker, text)
            except UnsupportedAccent:
                continue
            except NothingToPronounce:
                return b""
            return (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
        raise UnsupportedAccent


def failure(status: int, message: str) -> web.Response:
    kind = "server_error" if status >= 500 else "invalid_request_error"
    return web.json_response(
        {"error": {"message": message, "type": kind}}, status=status
    )


async def read_object(request: web.Request) -> dict[str, Any] | None:
    try:
        body = await request.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def create_app(
    config: Config, speaker_factory: Callable[[Config], Speaker]
) -> web.Application:
    entry = config["models"][0]
    engine = Engine(config, speaker_factory)

    async def lifespan(app: web.Application) -> AsyncIterator[None]:
        await engine.run(engine.load)
        yield
        await engine.run(engine.unload)
        engine.executor.shutdown()

    async def health(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "backend": "cpu",
                "models": len(config["models"]),
                "ui": False,
                "ui_management": config["ui_management"],
            }
        )

    async def models(request: web.Request) -> web.Response:
        state = {
            "id": entry["id"],
            "object": "model",
            "family": entry["family"],
            "task": entry["task"],
            "mode": entry["mode"],
            "loaded": engine.speaker is not None,
            "path": entry["path"],
        }
        return web.json_response({"object": "list", "data": [state]})

    async def load(request: web.Request) -> web.Response:
        if not config["ui_management"]:
            return failure(403, "ui_management is off")
        body = await read_object(request)
        if body is None:
            return failure(400, "expected a JSON object")
        if body.get("id") != entry["id"]:
            return failure(404, f"unknown model id: {body.get('id')!r}")
        try:
            await engine.run(engine.load)
        except LoadFailed as error:
            return failure(500, str(error))
        return web.json_response({"id": entry["id"], "loaded": True})

    async def unload(request: web.Request) -> web.Response:
        body = await read_object(request)
        ids = body.get("model_ids") if body is not None else None
        if not isinstance(ids, list):
            return failure(400, "expected a list in model_ids")
        unloaded = entry["id"] in ids and await engine.run(engine.unload)
        return web.json_response(
            {
                "unloaded": [entry["id"]] if unloaded else [],
                "not_found": [name for name in ids if name != entry["id"]],
            }
        )

    async def speech(request: web.Request) -> web.Response:
        body = await read_object(request)
        if body is None:
            return failure(400, "expected a JSON object")
        if body.get("model") != entry["id"]:
            return failure(404, f"unknown model id: {body.get('model')!r}")
        text = body.get("input")
        if not isinstance(text, str):
            return failure(400, "expected a string in input")
        response_format = body.get("response_format", "wav")
        if response_format not in ("pcm", "wav"):
            return failure(400, "expected pcm or wav in response_format")
        start = perf_counter()
        pieces = utterances(text.replace("+", " плюс "))
        spoken: list[bytes] = []
        try:
            for piece in pieces:
                spoken.append(await engine.run(partial(engine.speak, piece)))
        except SpeechFailed as error:
            log.error("speech failed: %s", error)
            return failure(500, "speech synthesis failed")
        pcm = b"".join(spoken) or SILENCE
        log.info(
            "speech chars=%d pieces=%d audio_ms=%d took_ms=%d",
            len(text),
            len(pieces),
            len(pcm) * 1000 // (SAMPLE_RATE * 2),
            (perf_counter() - start) * 1000,
        )
        if response_format == "pcm":
            return web.Response(body=pcm, content_type="audio/pcm")
        return web.Response(body=wav_bytes(pcm), content_type="audio/wav")

    app = web.Application(client_max_size=MAX_BODY)
    app.cleanup_ctx.append(lifespan)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/models/load", load)
    app.router.add_post("/v1/tasks/unload_models", unload)
    app.router.add_post("/v1/audio/speech", speech)
    return app


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m voca.tts.server")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    app = create_app(config, tiny_vanya_speaker)
    try:
        web.run_app(
            app,
            host=config["host"],
            port=config["port"],
            access_log=None,
            handler_cancellation=True,
        )
    except (LoadFailed, OSError) as error:
        print(f"voca.tts.server: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
