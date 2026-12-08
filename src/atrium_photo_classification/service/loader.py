"""Classifier and embedder loading (local dir or Hugging Face Hub)."""

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .. import embeddings as em
from .. import model as mdl
from ..rocrate import sha256_file
from .config import Config

logger = logging.getLogger(__name__)

Status = Literal["loading", "ready", "failed"]


@dataclass(frozen=True)
class LoadedModel:
    model: mdl.Model
    embedder: em.Embedder
    model_dir: Path
    model_json_sha256: str
    model_json_size: int
    weights_sha256: str
    weights_size: int
    source: dict


def resolve_model_dir(cfg: Config) -> tuple[Path, dict]:
    """Return the local directory with model.json/weights.npz and source."""
    if cfg.model_dir is not None:
        return cfg.model_dir, {"type": "local"}
    assert cfg.model_repo is not None
    from huggingface_hub import snapshot_download
    local = snapshot_download(
        repo_id=cfg.model_repo,
        revision=cfg.model_revision,
        allow_patterns=[mdl.MODEL_JSON, mdl.WEIGHTS],
    )
    source: dict = {"type": "huggingface", "repo": cfg.model_repo}
    if cfg.model_revision:
        source["revision"] = cfg.model_revision
    return Path(local), source


class ServiceState:
    """Thread-safe container for asynchronous model loading and inference."""

    def __init__(self, config: Config):
        self.config = config
        self._state_lock = threading.Lock()
        self.infer_lock = threading.Lock()
        self._done = threading.Event()
        self._status: Status = "loading"
        self._loaded: LoadedModel | None = None
        self._error: str | None = None
        self._thread: threading.Thread | None = None

    @property
    def status(self) -> Status:
        with self._state_lock:
            return self._status

    @property
    def loaded(self) -> LoadedModel | None:
        with self._state_lock:
            return self._loaded

    @property
    def error(self) -> str | None:
        with self._state_lock:
            return self._error

    def load_sync(self) -> None:
        """Load classifier and embedder, updating readiness state."""
        try:
            model_dir, source = resolve_model_dir(self.config)
            classifier = mdl.load(model_dir)
            mj = model_dir / mdl.MODEL_JSON
            wt = model_dir / mdl.WEIGHTS
            mj_sha, mj_size = sha256_file(mj), mj.stat().st_size
            wt_sha, wt_size = sha256_file(wt), wt.stat().st_size
            embedder = em.get_embedder(
                classifier.embedding_model,
                device=self.config.device,
                precision=self.config.precision,
            )
            loaded = LoadedModel(
                model=classifier,
                embedder=embedder,
                model_dir=model_dir,
                model_json_sha256=mj_sha,
                model_json_size=mj_size,
                weights_sha256=wt_sha,
                weights_size=wt_size,
                source=source,
            )
        except Exception as e:  # noqa: BLE001 - capture any startup load error
            logger.exception("failed to load model: %s", e)
            with self._state_lock:
                self._status = "failed"
                self._error = str(e)
            self._done.set()
            return
        with self._state_lock:
            self._loaded = loaded
            self._status = "ready"
            self._error = None
        self._done.set()

    def start_loading(self) -> None:
        """Spawn a background daemon thread to load the classifier and CLIP."""
        with self._state_lock:
            if self._thread is not None:
                return
            t = threading.Thread(target=self.load_sync, name="model-loader",
                                 daemon=True)
            self._thread = t
        t.start()

    def wait_ready(self, timeout: float | None = None) -> bool:
        """Wait until loading finishes; return True if status is ready."""
        self._done.wait(timeout)
        return self.status == "ready"
