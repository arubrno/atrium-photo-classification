"""Minimal RO-Crate 1.2 writer with the Process Run Crate 0.5 profile.

One crate describes one run of the tool: one ``CreateAction`` with the
tool as instrument, inputs and parameters as object, written files and
metrics as result. Inputs outside the run directory are contextual
entities, never data entities, so the crate stays valid without them.
"""

import datetime as dt
import hashlib
import json
import mimetypes
import uuid
from pathlib import Path

from . import NAME, REPOSITORY, __version__

CONTEXT = "https://w3id.org/ro/crate/1.2/context"
SPEC = "https://w3id.org/ro/crate/1.2"
PROFILE = "https://w3id.org/ro/wfrun/process/0.5"
METADATA = "ro-crate-metadata.json"
TOOL_ID = "#tool"
ACTION_ID = "#run"
COMPLETED = "http://schema.org/CompletedActionStatus"
FAILED = "http://schema.org/FailedActionStatus"
FORMATS = {".csv": "text/csv", ".json": "application/json",
           ".npz": "application/x-npz",
           ".parquet": "application/vnd.apache.parquet"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _value(v):
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    return json.dumps(v, sort_keys=True)


class RunCrate:
    """Collects what a run read, used and wrote, then writes the crate."""

    def __init__(self, command: str, run_dir: Path | None = None):
        self.command = command
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.start = now()
        self.inputs: list[dict] = []
        self.params: list[dict] = []
        self.metrics: list[dict] = []
        self.notes: list[str] = []

    def input_entity(self, role: str, name: str, sha256: str, size: int,
                     description: str) -> None:
        """An input described by name, size and precomputed SHA-256."""
        self.inputs.append({
            "@id": f"#input-{role}", "@type": "CreativeWork",
            "name": name, "description": description,
            "sha256": sha256, "contentSize": str(size)})

    def input_file(self, role: str, path: Path, description: str) -> None:
        """An input file outside the run directory, by name and checksum."""
        path = Path(path)
        self.input_entity(role, path.name, sha256_file(path),
                          path.stat().st_size, description)

    def input_bytes(self, role: str, name: str, data: bytes,
                    description: str) -> None:
        """An in-memory input payload described by name, size and SHA-256."""
        digest = hashlib.sha256(data).hexdigest()
        self.input_entity(role, name, digest, len(data), description)

    def input_metadata_set(self, role: str, name: str, count: int,
                           digest: str, description: str) -> None:
        """A set of metadata files, by count and one checksum.

        The checksum is the SHA-256 of the sorted lines
        '<relative path>\t<sha256 of the file>'.
        """
        self.inputs.append({
            "@id": f"#input-{role}", "@type": "Collection",
            "name": name, "description": description,
            "collectionSize": count, "sha256": digest})

    def input_images(self, count: int, digest: str) -> None:
        """A set of input images: count and checksum, never the images."""
        self.inputs.append({
            "@id": "#input-images", "@type": "Collection",
            "name": "input images",
            "description": "Images read by the run. The checksum is the "
                           "SHA-256 of the sorted lines "
                           "'<id>\\t<sha256 of the file>'.",
            "collectionSize": count, "sha256": digest})

    def decoding_warnings(self, warnings) -> None:
        """Number of images per decoding warning code, never the ids."""
        ids_by_code: dict[str, set[str]] = {}
        for image_id, code, _ in warnings or []:
            ids_by_code.setdefault(code, set()).add(image_id)
        for code in sorted(ids_by_code):
            self.param(f"decoding_warnings:{code}", len(ids_by_code[code]))

    def param(self, name: str, value) -> None:
        self.params.append({"@id": f"#param-{name}",
                            "@type": "PropertyValue",
                            "name": name, "value": _value(value)})

    def metric(self, name: str, value) -> None:
        self.metrics.append({"@id": f"#metric-{name}",
                             "@type": "PropertyValue",
                             "name": name, "value": _value(value)})

    def note(self, text: str) -> None:
        self.notes.append(text)

    def _tool_entity(self) -> dict:
        return {"@id": TOOL_ID, "@type": "SoftwareApplication", "name": NAME,
                "softwareVersion": __version__, "url": REPOSITORY}

    def create_action(self, error: str | None = None) -> dict:
        """Self-contained CreateAction with inlined entities (no disk I/O)."""
        action = {
            "@id": f"urn:uuid:{uuid.uuid4()}",
            "@type": "CreateAction",
            "name": f"{NAME} {self.command}",
            "instrument": self._tool_entity(),
            "object": [dict(e) for e in self.inputs]
            + [dict(e) for e in self.params],
            "startTime": self.start, "endTime": now(),
            "actionStatus": {"@id": FAILED if error else COMPLETED}}
        if self.metrics:
            action["result"] = [dict(e) for e in self.metrics]
        if error:
            action["error"] = error
        if self.notes:
            action["description"] = " ".join(self.notes)
        return action

    def _files(self) -> list[dict]:
        assert self.run_dir is not None
        out = []
        for p in sorted(self.run_dir.rglob("*")):
            if not p.is_file() or p.name == METADATA:
                continue
            rel = p.relative_to(self.run_dir).as_posix()
            fmt = FORMATS.get(p.suffix) or mimetypes.guess_type(p.name)[0]
            e = {"@id": rel, "@type": "File", "name": p.name,
                 "sha256": sha256_file(p),
                 "contentSize": str(p.stat().st_size)}
            if fmt:
                e["encodingFormat"] = fmt
            out.append(e)
        return out

    def write(self, error: str | None = None) -> Path:
        if self.run_dir is None:
            raise ValueError("run_dir is required to write an RO-Crate")
        files = self._files()
        ref = lambda es: [{"@id": e["@id"]} for e in es]  # noqa: E731
        action = {
            "@id": ACTION_ID, "@type": "CreateAction",
            "name": f"{NAME} {self.command}",
            "instrument": {"@id": TOOL_ID},
            "object": ref(self.inputs) + ref(self.params),
            "result": ref(files) + ref(self.metrics),
            "startTime": self.start, "endTime": now(),
            "actionStatus": {"@id": FAILED if error else COMPLETED}}
        if error:
            action["error"] = error
        if self.notes:
            action["description"] = " ".join(self.notes)
        graph = [
            {"@id": METADATA, "@type": "CreativeWork",
             "conformsTo": {"@id": SPEC}, "about": {"@id": "./"}},
            {"@id": "./", "@type": "Dataset",
             "name": f"{NAME} {self.command} run",
             "description": f"Outputs and paradata of one run of "
                            f"'{NAME} {self.command}'.",
             "datePublished": self.start[:10],
             "conformsTo": {"@id": PROFILE},
             "hasPart": ref(files), "mentions": {"@id": ACTION_ID}},
            {"@id": PROFILE, "@type": ["CreativeWork", "Profile"],
             "name": "Process Run Crate", "version": "0.5"},
            self._tool_entity(),
            action, *files, *self.inputs, *self.params, *self.metrics]
        path = self.run_dir / METADATA
        path.write_text(json.dumps({"@context": CONTEXT, "@graph": graph},
                                   ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        return path
