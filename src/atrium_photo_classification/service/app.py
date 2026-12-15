"""FastAPI application for photo classification."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import FastAPI, File, HTTPException, Request, UploadFile

from .. import NAME, __version__
from .. import embeddings as em
from .. import images as im_mod
from .. import model as mdl
from .. import predict as pr
from ..errors import ToolError
from ..rocrate import RunCrate
from .config import Config, load_config
from .loader import LoadedModel, ServiceState

CHUNK_BYTES = 64 * 1024
# Extra allowance over MAX_UPLOAD_MB when pre-checking raw Content-Length
# so multipart boundaries do not trigger false 413 rejections.
MULTIPART_OVERHEAD_BYTES = 1024 * 1024


async def _read_bounded(upload: UploadFile, remaining: int,
                        max_mb: float) -> bytes:
    buf = bytearray()
    while True:
        chunk = await upload.read(CHUNK_BYTES)
        if not chunk:
            break
        if len(buf) + len(chunk) > remaining:
            raise HTTPException(
                status_code=413,
                detail=f"upload exceeds MAX_UPLOAD_MB ({max_mb:g} MB)",
            )
        buf.extend(chunk)
    return bytes(buf)


def _check_content_length(request: Request, cfg: Config) -> None:
    """Refuse a request whose declared size is over the upload limit."""
    content_len = request.headers.get("content-length")
    if content_len is None:
        return
    try:
        too_big = int(content_len) > (cfg.max_upload_bytes
                                      + MULTIPART_OVERHEAD_BYTES)
    except ValueError:
        return
    if too_big:
        raise HTTPException(
            status_code=413,
            detail=f"upload exceeds MAX_UPLOAD_MB ({cfg.max_upload_mb:g} MB)",
        )


async def _decode_uploads(files: list[UploadFile], cfg: Config
                          ) -> tuple[list[tuple[str, object, str]],
                                     list[tuple[str, str, str]]]:
    """Read and decode uploaded images within the limits.

    Returns (id, image, sha256) items and (id, code, message) warnings;
    raises 413 over MAX_IMAGES or MAX_UPLOAD_MB and 422 for a missing or
    duplicate filename or an undecodable image.
    """
    if len(files) > cfg.max_images:
        raise HTTPException(
            status_code=413,
            detail=f"too many images ({len(files)}); "
                   f"MAX_IMAGES is {cfg.max_images}",
        )
    remaining = cfg.max_upload_bytes
    seen: set[str] = set()
    decoded: list[tuple[str, object, str]] = []
    warnings: list[tuple[str, str, str]] = []
    for upload in files:
        name = Path(upload.filename or "").name
        if not name:
            raise HTTPException(status_code=422,
                                detail="uploaded file has no filename")
        if name in seen:
            raise HTTPException(status_code=422,
                                detail=f"duplicate filename {name!r}")
        seen.add(name)
        data = await _read_bounded(upload, remaining, cfg.max_upload_mb)
        remaining -= len(data)
        try:
            im, digest, image_warnings = im_mod.decode(data)
        except Exception as e:  # noqa: BLE001 - any image decoding error
            raise HTTPException(
                status_code=422,
                detail=f"cannot decode image {name!r}: {e}",
            ) from None
        decoded.append((name, im, digest))
        warnings.extend((name, c, m) for c, m in image_warnings)
    return decoded, warnings


def _model_crate(loaded: LoadedModel) -> RunCrate:
    crate = RunCrate("predict")
    crate.input_entity("model", mdl.MODEL_JSON, loaded.model_json_sha256,
                       loaded.model_json_size, "model description")
    crate.input_entity("model-weights", mdl.WEIGHTS, loaded.weights_sha256,
                       loaded.weights_size, "model weights")
    crate.param("embedding_model", loaded.model.embedding_model)
    return crate


def _predict_images(loaded: LoadedModel, infer_lock,
                    decoded: list[tuple[str, object, str]],
                    batch_size: int,
                    warnings: list[tuple[str, str, str]]) -> dict:
    crate = _model_crate(loaded)
    crate.param("device", loaded.embedder.device)
    crate.param("precision", loaded.embedder.precision)
    crate.param("batch_size", batch_size)
    for k, v in loaded.embedder.versions().items():
        crate.param(f"{k}_version", v)
    with infer_lock:
        emb = em.embed_loaded(decoded, loaded.embedder, batch_size)
        proba = loaded.model.predict_proba(emb.vectors)
    assert emb.image_digest is not None
    crate.input_images(len(decoded), emb.image_digest)
    crate.decoding_warnings(warnings)
    rows = pr.format_rows(emb.ids, proba, loaded.model.categories)
    items = [{"id": i, "code": c, "message": m}
             for i, c, m in sorted(warnings, key=lambda w: (w[0], w[1]))]
    return {"predictions": rows, "warnings": items,
            "paradata": crate.create_action()}


def _embed_images(loaded: LoadedModel, infer_lock,
                  decoded: list[tuple[str, object, str]], batch_size: int,
                  warnings: list[tuple[str, str, str]]) -> dict:
    crate = RunCrate("embed")
    crate.param("embedding_model", loaded.model.embedding_model)
    crate.param("device", loaded.embedder.device)
    crate.param("precision", loaded.embedder.precision)
    crate.param("batch_size", batch_size)
    for k, v in loaded.embedder.versions().items():
        crate.param(f"{k}_version", v)
    with infer_lock:
        emb = em.embed_loaded(decoded, loaded.embedder, batch_size)
    assert emb.image_digest is not None
    crate.input_images(len(decoded), emb.image_digest)
    crate.decoding_warnings(warnings)
    order = sorted(range(len(emb.ids)), key=lambda i: emb.ids[i])
    items = [{"id": emb.ids[i], "vector": emb.vectors[i].tolist()}
             for i in order]
    warn = [{"id": i, "code": c, "message": m}
            for i, c, m in sorted(warnings, key=lambda w: (w[0], w[1]))]
    return {"embedding_model": loaded.model.embedding_model,
            "dimension": int(emb.vectors.shape[1]),
            "embeddings": items, "warnings": warn,
            "paradata": crate.create_action()}


def _predict_embeddings(loaded: LoadedModel, infer_lock, data: bytes,
                        filename: str) -> dict:
    emb = em.read_bytes(data, filename)
    em.check_model(emb, loaded.model.embedding_model, filename)
    crate = _model_crate(loaded)
    crate.input_bytes("embeddings", filename, data, "embeddings file")
    with infer_lock:
        proba = loaded.model.predict_proba(emb.vectors)
    rows = pr.format_rows(emb.ids, proba, loaded.model.categories)
    return {"predictions": rows, "warnings": [],
            "paradata": crate.create_action()}


def _require_ready(state: ServiceState) -> LoadedModel:
    loaded = state.loaded
    if state.status != "ready" or loaded is None:
        detail = state.error if state.status == "failed" else "loading models"
        raise HTTPException(status_code=503, detail=detail)
    return loaded


def create_app(config: Config | None = None, *,
               state: ServiceState | None = None,
               auto_load: bool = True) -> FastAPI:
    """Create the FastAPI app.

    When ``state`` is omitted, ``config`` (or ``load_config()``) is validated
    synchronously on lifespan startup and models load in a background thread
    so ``/health`` returns 200 and ``/ready`` returns 503 during startup.
    """
    holder: dict[str, ServiceState] = {}
    if state is not None:
        holder["state"] = state

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if "state" not in holder:
            cfg = config if config is not None else load_config()
            holder["state"] = ServiceState(cfg)
            if auto_load:
                holder["state"].start_loading()
        yield

    app = FastAPI(title=NAME, version=__version__, lifespan=lifespan)

    def get_state() -> ServiceState:
        if "state" not in holder:
            raise HTTPException(status_code=503, detail="service starting")
        return holder["state"]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict:
        _require_ready(get_state())
        return {"status": "ready"}

    @app.get("/info")
    def info() -> dict:
        st = get_state()
        loaded = _require_ready(st)
        return {
            "service": NAME,
            "version": __version__,
            "embedding_model": loaded.model.embedding_model,
            "categories": list(loaded.model.categories),
            "device": loaded.embedder.device,
            "precision": loaded.embedder.precision,
            "batch_size": st.config.batch_size,
            "model_source": loaded.source,
            "limits": {
                "max_upload_mb": st.config.max_upload_mb,
                "max_images": st.config.max_images,
            },
        }

    @app.post("/predict")
    async def predict(
        request: Request,
        files: Annotated[list[UploadFile] | None, File()] = None,
        embeddings: Annotated[UploadFile | None, File()] = None,
    ) -> dict:
        st = get_state()
        loaded = _require_ready(st)
        cfg = st.config

        _check_content_length(request, cfg)

        has_files = bool(files)
        has_emb = embeddings is not None
        if has_files and has_emb:
            raise HTTPException(
                status_code=422,
                detail="give 'files' or 'embeddings', not both",
            )
        if not has_files and not has_emb:
            raise HTTPException(
                status_code=422,
                detail="give 'files' or 'embeddings'",
            )

        if has_emb:
            assert embeddings is not None
            data = await _read_bounded(embeddings, cfg.max_upload_bytes,
                                       cfg.max_upload_mb)
            name = Path(embeddings.filename or "embeddings.parquet").name
            try:
                return await anyio.to_thread.run_sync(
                    _predict_embeddings, loaded, st.infer_lock, data, name)
            except ToolError as e:
                raise HTTPException(status_code=422, detail=str(e)) from None

        assert files is not None
        decoded, warnings = await _decode_uploads(files, cfg)

        try:
            return await anyio.to_thread.run_sync(
                _predict_images, loaded, st.infer_lock, decoded,
                cfg.batch_size, warnings)
        except ToolError as e:
            raise HTTPException(status_code=422, detail=str(e)) from None

    @app.post("/embed")
    async def embed(
        request: Request,
        files: Annotated[list[UploadFile] | None, File()] = None,
    ) -> dict:
        st = get_state()
        loaded = _require_ready(st)
        cfg = st.config
        _check_content_length(request, cfg)
        if not files:
            raise HTTPException(status_code=422, detail="give 'files'")
        decoded, warnings = await _decode_uploads(files, cfg)
        try:
            return await anyio.to_thread.run_sync(
                _embed_images, loaded, st.infer_lock, decoded,
                cfg.batch_size, warnings)
        except ToolError as e:
            raise HTTPException(status_code=422, detail=str(e)) from None

    return app
