"""Clean-room provenance policy: exact byte identity, explicit source and license evidence.

The ledger is an operator-controlled trust root, not a proof of authorship. Keep it
in reviewed storage. No legacy dataset, cache, or checkpoint can bootstrap a run.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

LEDGER_NAME = "LICENSE_LEDGER.jsonl"
VROID_LICENSE = "VRoid-Studio-Art11-Commercial"  # local policy ID, not an SPDX identifier
LICENSE_URLS = {
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    VROID_LICENSE: "https://vroid.com/en/studio/guidelines",
}
ALLOWED_COMMERCIAL_LICENSES = frozenset(LICENSE_URLS)
SOURCE_NAMES = (
    "01_blender_cc0", "02_mpfb2_makehuman", "03_vroid_commercial",
    "04_open_source_avatars", "05_objaverse_cc0_ccby", "06_blender_studio_lowpoly",
)
BLOCKED = ("_quarantine", "usc-hairsalon", "processed-flow-v1")
HEX = re.compile(r"[0-9a-f]{64}\Z")


def _reject_name(value: str) -> None:
    folded = value.casefold()
    if any(term in folded for term in BLOCKED):
        raise PermissionError(f"Non-commercial/quarantined path: {value}")


def safe_path(value: str | Path, *, within: Path | None = None) -> Path:
    """Check the spelling, every ancestor (including junctions), and resolved path."""
    _reject_name(str(value))
    path = Path(value).expanduser().absolute()
    _reject_name(str(path))
    try:
        for part in (path, *path.parents):
            _reject_name(str(part.resolve()))
        path = path.resolve()
    except (OSError, RuntimeError) as exc:
        raise PermissionError(f"Cannot resolve clean-room path: {value}") from exc
    if within is not None and not path.is_relative_to(safe_path(within)):
        raise PermissionError(f"Path escapes source/dataset root: {value}")
    return path


def sha256_file(path: str | Path) -> str:
    with safe_path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_cc(value: str) -> str:
    """Accept explicit versions only (CC0 has only one version)."""
    key = str(value).strip().rstrip("/").casefold()
    aliases = {"cc0": "CC0-1.0", "cc0 1.0": "CC0-1.0", "cc by 4.0": "CC-BY-4.0"}
    for spdx in ("CC0-1.0", "CC-BY-4.0"):
        aliases[spdx.casefold()] = spdx
        url = LICENSE_URLS[spdx].rstrip("/")
        for suffix in ("", "/legalcode", "/deed.en"):
            aliases[url + suffix] = aliases[url.replace("https:", "http:") + suffix] = spdx
    if key not in aliases:
        raise PermissionError(f"Missing, ambiguous or non-commercial license: {value!r}")
    return aliases[key]


def credit(title: str, creator: str, url: str, license_spdx: str, changes: str) -> dict:
    return dict(title=title, creator=creator, url=url, license_spdx=license_spdx, changes=changes)


def evidence(path: Path, root: Path, role: str = "asset") -> dict:
    path = safe_path(path, within=root)
    return {"path": path.relative_to(safe_path(root)).as_posix(), "sha256": sha256_file(path), "role": role}


def _relative(raw: str) -> PurePosixPath:
    _reject_name(raw)
    p = PurePosixPath(raw)
    if not p.parts or p.is_absolute() or p.as_posix() != raw or ".." in p.parts or re.search(r"[\\:\x00-\x1f]", raw):
        raise PermissionError(f"Invalid ledger relative path: {raw!r}")
    return p


def _validate(row: dict) -> None:
    try:
        if not isinstance(row, dict) or row["version"] != 1:
            raise ValueError("unknown ledger version")
        filename = _relative(row["file"])
        if filename.suffix.casefold() != ".npz" or not HEX.fullmatch(row["sha256"]):
            raise ValueError("invalid sample file or SHA-256")
        source, license_id = row["source"], row["license_spdx"]
        if source not in SOURCE_NAMES or license_id not in ALLOWED_COMMERCIAL_LICENSES:
            raise ValueError("source or license not allowed")
        if (source == SOURCE_NAMES[2]) != (license_id == VROID_LICENSE):
            raise ValueError("VRoid Art. 11 is only allowed for stock VRoid exports")
        if source == SOURCE_NAMES[0] and license_id != "CC0-1.0":
            raise ValueError("Blender source must be CC0")
        for key in ("group", "variant"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"missing {key}")
            _reject_name(row[key])
        if not isinstance(row["inputs"], list) or not row["inputs"]:
            raise ValueError("missing input evidence")
        roles = {item["role"] for item in row["inputs"]}
        if source == SOURCE_NAMES[0] and "generator" not in roles:
            raise ValueError("missing CC0 generator identity")
        if source != SOURCE_NAMES[0] and "asset" not in roles:
            raise ValueError("missing original asset identity")
        if source in {SOURCE_NAMES[2], SOURCE_NAMES[3]} and "license" not in roles:
            raise ValueError("missing VRM license evidence")
        for item in row["inputs"]:
            _relative(item["path"])
            if not HEX.fullmatch(item["sha256"]) or item["role"] not in {"asset", "license", "generator", "scalp"}:
                raise ValueError("invalid input evidence")
        credits = row["attribution"]
        if not isinstance(credits, list) or not credits or license_id not in {a["license_spdx"] for a in credits}:
            raise ValueError("missing license attribution")
        for a in credits:
            if a["license_spdx"] not in {license_id, "CC0-1.0"}:
                raise ValueError("incompatible attributed license")
            for key in ("title", "creator", "url", "changes"):
                if not isinstance(a[key], str) or not a[key].strip():
                    raise ValueError(f"missing attribution {key}")
            url = urlsplit(a["url"])
            if url.scheme != "https" or not url.hostname:
                raise ValueError("attribution requires an HTTPS source URL")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise PermissionError(f"Invalid clean-room record: {exc}") from exc


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def read_ledger(path: str | Path) -> dict[str, dict]:
    path = safe_path(path)
    rows = {}
    names = set()
    try:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line, object_pairs_hook=_unique_keys)
                    _validate(row)
                    name = row["file"].casefold()
                    if name in names:
                        raise ValueError("duplicate sample path")
                    names.add(name)
                    rows[row["file"]] = row
                except (ValueError, PermissionError) as exc:
                    raise PermissionError(f"{path}:{number}: {exc}") from exc
    except (OSError, UnicodeError) as exc:
        raise PermissionError(f"Cannot read clean-room ledger: {path}: {exc}") from exc
    return rows


def read_verified_sample(path: Path, digest: str) -> bytes:
    """Hash the bytes actually passed to NumPy, so a later swap cannot bypass the gate."""
    try:
        payload = safe_path(path).read_bytes()
    except OSError as exc:
        raise PermissionError(f"Cannot read clean-room sample: {path}") from exc
    if hashlib.sha256(payload).hexdigest() != digest:
        raise PermissionError(f"Clean-room sample SHA-256 mismatch: {path}")
    return payload


def verify_cleanroom_dataset(data_dir: str | Path, ledger_path: str | Path) -> dict[Path, dict]:
    root = safe_path(data_dir)
    records = read_ledger(ledger_path)
    if not root.is_dir():
        raise PermissionError(f"Missing clean-room data directory: {root}")
    verified = {}
    seen = set()
    groups_by_digest = {}

    def walk_error(exc):
        raise PermissionError(f"Cannot enumerate clean-room dataset: {exc}") from exc

    for parent, dirs, files in os.walk(root, followlinks=False, onerror=walk_error):
        for name in dirs:
            child = Path(parent) / name
            resolved = safe_path(child, within=root)
            if child != resolved or child.is_symlink():
                raise PermissionError(f"Linked dataset subdirectory: {child}")
        for name in sorted(files):
            if Path(name).suffix.casefold() != ".npz":
                continue
            item = Path(parent) / name
            path = safe_path(item, within=root)
            rel = item.relative_to(root).as_posix()
            if path != item or item.is_symlink():
                raise PermissionError(f"Linked dataset sample: {item}")
            if rel not in records:
                raise PermissionError(f"Unregistered clean-room sample: {rel}")
            try:
                digest = sha256_file(path)
            except OSError as exc:
                raise PermissionError(f"Cannot hash clean-room sample: {path}") from exc
            if digest != records[rel]["sha256"]:
                raise PermissionError(f"Clean-room sample SHA-256 mismatch: {path}")
            row = records[rel]
            group = (row["source"], row["group"])
            keys = [("sample", digest)]
            if row["source"] != SOURCE_NAMES[0]:
                keys += [("asset", i["sha256"]) for i in row["inputs"] if i["role"] == "asset"]
            for key in keys:
                if groups_by_digest.setdefault(key, group) != group:
                    raise PermissionError(f"Identical {key[0]} assigned to several groups or sources: {rel}")
            verified[path] = row
            seen.add(rel)
    if not verified or seen != records.keys():
        raise PermissionError(f"Empty dataset or stale ledger entries: {sorted(records.keys() - seen)[:5]}")
    return verified


def atomic_write(path: Path, content: bytes) -> None:
    """Publish a complete file or leave the previous file intact."""
    safe_path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def publish_sample(output: Path, filename: str, sample: dict, *, source: str, group: str,
                   variant: str, license_spdx: str, inputs: list, attribution: list) -> Path:
    """Single-writer transaction. Identical reruns are idempotent; never relabel a file."""
    import numpy as np

    output = safe_path(output)
    path = safe_path(output / _relative(filename), within=output)
    if path.parent != output or path.name != filename:
        raise PermissionError("Converters require a flat, unlinked sample path")
    payload = io.BytesIO()
    np.savez_compressed(payload, **sample)
    blob = payload.getvalue()
    row = dict(version=1, file=filename, sha256=hashlib.sha256(blob).hexdigest(), source=source,
               group=group, variant=variant, license_spdx=license_spdx, inputs=inputs, attribution=attribution)
    _validate(row)
    output.mkdir(parents=True, exist_ok=True)
    ledger = output / LEDGER_NAME
    lock = safe_path(output / (LEDGER_NAME + ".lock"), within=output)
    if lock != output / (LEDGER_NAME + ".lock"):
        raise PermissionError("Linked clean-room ledger lock")
    with lock.open("xb"):
        pass
    try:
        safe_path(ledger, within=output)
        if ledger.is_symlink():
            raise PermissionError("Linked clean-room ledger")
        rows = read_ledger(ledger) if ledger.exists() else {}
        old = rows.get(filename)
        if old == row and path.is_file() and sha256_file(path) == row["sha256"]:
            return path
        if old or path.exists() or filename.casefold() in {n.casefold() for n in rows}:
            raise PermissionError(f"Refusing to overwrite or relicense {path}")
        rows[filename] = row
        atomic_write(path, blob)
        try:
            atomic_write(ledger, b"".join(_json(item) + b"\n" for item in rows.values()))
        except Exception:
            path.unlink()
            raise
        return path
    finally:
        lock.unlink()


def _json(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def dataset_provenance(records: dict[str, dict]) -> dict:
    for name, row in records.items():
        _validate(row)
        if name != row["file"]:
            raise PermissionError("Inconsistent provenance filename")
    return {"policy_version": 1, "dataset_sha256": hashlib.sha256(_json(records)).hexdigest(),
            "samples": records}


def require_checkpoint_provenance(checkpoint: dict, expected: dict) -> dict:
    proof = checkpoint.get("cleanroom_provenance")
    if proof != expected or not expected["samples"]:
        raise PermissionError("Checkpoint was not bound to this verified clean-room dataset")
    split = checkpoint.get("cleanroom_split")
    if not isinstance(split, dict) or set(split) != {"train", "validation"}:
        raise PermissionError("Checkpoint is missing its clean-room split")
    train, val = split["train"], split["validation"]
    records = expected["samples"]
    if (not isinstance(train, list) or not isinstance(val, list) or not train or not val
            or any(not isinstance(n, str) for n in train + val) or len(set(train + val)) != len(train + val)
            or set(train + val) != set(records)):
        raise PermissionError("Checkpoint split does not partition the verified dataset")
    def groups(names):
        return {(records[n]["source"], records[n]["group"]) for n in names}
    if groups(train) & groups(val):
        raise PermissionError("Checkpoint split leaks clean-room source groups")
    return split


def write_model_provenance(onnx: Path, checkpoint_sha256: str, proof: dict, split: dict, *,
                           model_sha256: str | None = None) -> None:
    onnx = safe_path(onnx)
    digest = sha256_file(onnx) if model_sha256 is None else model_sha256
    document = dict(proof, model=onnx.name, model_sha256=digest,
                    checkpoint_sha256=checkpoint_sha256, split=split)
    credits = {_json(a): a for row in proof["samples"].values() for a in row["attribution"]}
    def md(value):
        return re.sub(r"([\\`*_{}\[\]()#<>|])", r"\\\1", " ".join(str(value).split()))
    lines = ["# Third-party training data notices", "",
             "These notices cover the training inputs, not the license of the exported weights.",
             "VRoid Studio Art. 11 is a separate terms-of-use permission, not a Creative Commons license.", ""]
    for _, a in sorted(credits.items()):
        spdx = a["license_spdx"]
        lines += [f"- **{md(a['title'])}** — {md(a['creator'])}",
                  f"  - Source: {md(a['url'])}", f"  - License: [{spdx}]({LICENSE_URLS[spdx]})",
                  f"  - Changes: {md(a['changes'])}"]
    atomic_write(onnx.parent / "THIRD_PARTY_LICENSES.md", ("\n".join(lines) + "\n").encode("utf-8"))
    atomic_write(onnx.parent / "MODEL_PROVENANCE.json", _json(document) + b"\n")
