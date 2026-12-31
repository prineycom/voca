import ctypes
import gzip
import json
from array import array
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

VERSION = 10
SAMPLE_RATE = 16000
ERROR_SIZE = 512


class TinyASRError(Exception):
    pass


def open_library(path: Path) -> ctypes.CDLL:
    try:
        library = ctypes.CDLL(str(path))
    except OSError as error:
        raise TinyASRError(f"{path} не загружается: {error}") from None
    handle = ctypes.c_void_p
    text = ctypes.c_char_p
    size = ctypes.c_size_t
    signatures: dict[str, tuple[list[Any], Any]] = {
        "tinyasr_version": ([], ctypes.c_uint32),
        "tinyasr_load": ([text, size, text, size, text, size], handle),
        "tinyasr_free": ([handle], None),
        "tinyasr_set_threads": ([handle, ctypes.c_uint32], None),
        "tinyasr_file_new": ([handle, text, ctypes.c_uint32, text, size], handle),
        "tinyasr_file_set_context": (
            [handle, text, text, text, ctypes.c_float],
            None,
        ),
        "tinyasr_file_push": ([handle, ctypes.POINTER(ctypes.c_float), size], None),
        "tinyasr_file_finish": ([handle], None),
        "tinyasr_file_next": ([handle], text),
        "tinyasr_file_free": ([handle], None),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(library, name)
        function.argtypes = argtypes
        function.restype = restype
    return library


def join_words(words: Iterable[Mapping[str, Any]]) -> str:
    text = ""
    for word in words:
        if text and not word.get("join"):
            text += " "
        text += word["text"]
    return text


class TinyASR:
    def __init__(
        self,
        library: Path,
        model_path: Path,
        vad_path: Path,
        threads: int,
        options: Mapping[str, Any],
    ) -> None:
        self.language = str(options["language"]).encode()
        self.beam = int(options["beam"])
        self.empty_retry_beam = int(options["empty_retry_beam"])
        self.lead = round(float(options["lead_silence_s"]) * SAMPLE_RATE)
        self.context = str(options["context"]).encode()
        self.context_score = float(options["context_score"])
        self.library = open_library(library)
        version = self.library.tinyasr_version()
        if version != VERSION:
            raise TinyASRError(f"{library}: версия API {version}, нужна {VERSION}")
        model = gzip.decompress(model_path.read_bytes())
        vad = gzip.decompress(vad_path.read_bytes())
        error = ctypes.create_string_buffer(ERROR_SIZE)
        self.model = self.library.tinyasr_load(
            model, len(model), vad, len(vad), error, ERROR_SIZE
        )
        if not self.model:
            raise TinyASRError(f"{model_path}: {error.value.decode(errors='replace')}")
        self.library.tinyasr_set_threads(self.model, threads)

    def transcribe(self, pcm: array[float]) -> str:
        audio = array("f", bytes(4 * self.lead))
        audio.extend(pcm)
        samples = (ctypes.c_float * len(audio)).from_buffer(audio)
        text = self._decode(samples, len(audio), self.beam)
        if not text and self.empty_retry_beam > 0:
            text = self._decode(samples, len(audio), self.empty_retry_beam)
        return text

    def _decode(
        self, samples: ctypes.Array[ctypes.c_float], count: int, beam: int
    ) -> str:
        error = ctypes.create_string_buffer(ERROR_SIZE)
        file = self.library.tinyasr_file_new(
            self.model, self.language, beam, error, ERROR_SIZE
        )
        if not file:
            raise TinyASRError(error.value.decode(errors="replace"))
        try:
            self.library.tinyasr_file_set_context(
                file, None, self.context, None, self.context_score
            )
            self.library.tinyasr_file_push(file, samples, count)
            self.library.tinyasr_file_finish(file)
            words: list[Mapping[str, Any]] = []
            while (piece := self.library.tinyasr_file_next(file)) is not None:
                words.extend(json.loads(piece))
            return join_words(words)
        finally:
            self.library.tinyasr_file_free(file)

    def close(self) -> None:
        self.library.tinyasr_free(self.model)
        self.model = None
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim is not None:
            trim(0)
