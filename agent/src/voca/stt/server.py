import argparse
import asyncio
import io
import json
import sys
import wave
from array import array
from collections.abc import AsyncIterator, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

from aiohttp import web
from livekit import rtc

from voca.stt.tinyasr import SAMPLE_RATE, TinyASR, TinyASRError

MAX_BODY = 64 * 1024 * 1024
Config = Mapping[str, Any]


class Recognizer(Protocol):
    def transcribe(self, pcm: array[float]) -> str: ...

    def close(self) -> None: ...


class BadAudio(ValueError):
    pass


def tinyasr_recognizer(config: Config) -> Recognizer:
    entry = config["models"][0]
    return TinyASR(
        Path(config["library"]),
        Path(entry["path"]),
        Path(config["vad_path"]),
        config["threads"],
        entry["session_options"],
    )


def read_pcm(data: bytes) -> array[float]:
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
                raise BadAudio("нужен WAV PCM16 моно")
            rate = wav.getframerate()
            pcm = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError):
        raise BadAudio("нужен WAV PCM16 моно") from None
    if rate != SAMPLE_RATE and pcm:
        resampler = rtc.AudioResampler(
            rate, SAMPLE_RATE, quality=rtc.AudioResamplerQuality.HIGH
        )
        frames = resampler.push(bytearray(pcm)) + resampler.flush()
        pcm = b"".join(bytes(frame.data) for frame in frames)
    return array("f", (sample / 32768 for sample in array("h", pcm)))


class Engine:
    def __init__(
        self, config: Config, recognizer_factory: Callable[[Config], Recognizer]
    ) -> None:
        self.config = config
        self.factory = recognizer_factory
        self.recognizer: Recognizer | None = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")

    async def run[T](self, call: Callable[[], T]) -> T:
        return await asyncio.get_running_loop().run_in_executor(self.executor, call)

    def load(self) -> Recognizer:
        if self.recognizer is None:
            self.recognizer = self.factory(self.config)
        return self.recognizer

    def unload(self) -> bool:
        if self.recognizer is None:
            return False
        self.recognizer.close()
        self.recognizer = None
        return True

    def transcribe(self, data: bytes) -> str:
        pcm = read_pcm(data)
        return self.load().transcribe(pcm)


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
    config: Config, recognizer_factory: Callable[[Config], Recognizer]
) -> web.Application:
    entry = config["models"][0]
    engine = Engine(config, recognizer_factory)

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
            "loaded": engine.recognizer is not None,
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
        except (TinyASRError, OSError) as error:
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

    async def transcriptions(request: web.Request) -> web.Response:
        form = await request.post()
        if form.get("model") != entry["id"]:
            return failure(404, f"unknown model id: {form.get('model')!r}")
        file = form.get("file")
        if not isinstance(file, web.FileField):
            return failure(400, "expected a file field")
        data = file.file.read()
        try:
            text = await engine.run(lambda: engine.transcribe(data))
        except BadAudio as error:
            return failure(400, str(error))
        except (TinyASRError, OSError) as error:
            return failure(500, str(error))
        return web.json_response({"text": text})

    app = web.Application(client_max_size=MAX_BODY)
    app.cleanup_ctx.append(lifespan)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/models/load", load)
    app.router.add_post("/v1/tasks/unload_models", unload)
    app.router.add_post("/v1/audio/transcriptions", transcriptions)
    return app


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m voca.stt.server")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    app = create_app(config, tinyasr_recognizer)
    try:
        web.run_app(app, host=config["host"], port=config["port"])
    except (TinyASRError, OSError) as error:
        print(f"voca.stt.server: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
