"""Paper files of a Zotero-backed corpus: the PDF behind a paper, and whether a
paper that is not in the knowledge base can be ingested.

The WebUI's paper links open the library's own PDF when the server holds one
and fall back to the DOI page otherwise; the citation graph's "not in the
knowledge base" badge asks what can be done about a paper. This module answers
both from three places:

* Zotero's ``storage/<ATTACHMENT_KEY>/<file>.pdf`` (``ZOTERO_STORAGE``, else the
  ``storage`` directory beside ``ZOTERO_SQLITE``),
* a hold directory of converted documents waiting for release, named
  ``<KEY>__*.md`` (``ZOTERO_HOLD_DIR``), and
* the release-first file (``ZOTERO_RELEASE_FIRST_FILE``): one key per line,
  which the process that feeds the hold directory reads at every release and
  serves ahead of the rest of its next wave.

Keys come from ``zotero_metadata.json`` (:mod:`lightrag.zotero_citations`): a
paper is named by a DOI, an attachment key or a parent item key, and stands for
every attachment key that carries it. No path is built from anything but a
validated 8-character key and a directory listing or the metadata's file name's
base name, and a resolved file must lie inside the storage directory.

Every setting is read at call time. Fork-local (no upstream counterpart); the
routes are in ``lightrag/api/routers/graph_routes.py``.
"""

from __future__ import annotations

import fcntl
import os
import re
from pathlib import Path

from lightrag import zotero_add, zotero_citations, zotero_struct
from lightrag.constants import DEFAULT_INPUT_DIR
from lightrag.utils import logger

STORAGE_ENV = "ZOTERO_STORAGE"
HOLD_ENV = "ZOTERO_HOLD_DIR"
RELEASE_FIRST_ENV = "ZOTERO_RELEASE_FIRST_FILE"

_KEY_RE = re.compile(r"[A-Z0-9]{8}")
_PREFIX_RE = re.compile(r"^(zot:|doi:|https?://(dx\.)?doi\.org/)\s*", re.IGNORECASE)
# Explicit keys and resolved keys are capped so one request cannot fan out.
MAX_KEYS = 50

# Document statuses of a document on its way into the knowledge base.
_INGESTING = frozenset(
    {"pending", "parsing", "analyzing", "processing", "preprocessed"}
)

_SQL_OPEN_DOCUMENTS = """-- zotero_files:documents
SELECT file_path, status FROM LIGHTRAG_DOC_STATUS WHERE workspace = $1 AND status <> $2"""

# (metadata dict the index was built from, lower-case DOI -> attachment keys)
_doi_index: tuple[dict, dict[str, list[str]]] | None = None


def _path_setting(name: str) -> Path | None:
    value = (os.environ.get(name) or "").strip()
    return Path(os.path.expanduser(value)) if value else None


def storage_dir() -> Path | None:
    """Zotero's storage directory, or None when file features are off."""
    explicit = _path_setting(STORAGE_ENV)
    if explicit is not None:
        return explicit
    sqlite = _path_setting("ZOTERO_SQLITE")
    return sqlite.parent / "storage" if sqlite is not None else None


def hold_dir() -> Path | None:
    return _path_setting(HOLD_ENV)


def release_first_file() -> Path | None:
    return _path_setting(RELEASE_FIRST_ENV)


def _strip(paper: str) -> str:
    return _PREFIX_RE.sub("", (paper or "").strip()).strip()


def paper_doi(paper: str) -> str:
    """The DOI ``paper`` names, lower-cased; '' when it is not one."""
    d = _strip(paper).lower()
    return d if d.startswith("10.") and "/" in d else ""


def _by_doi(meta: dict) -> dict[str, list[str]]:
    global _doi_index
    if _doi_index is None or _doi_index[0] is not meta:
        index: dict[str, list[str]] = {}
        for key, entry in meta.items():
            if not (isinstance(entry, dict) and _KEY_RE.fullmatch(key)):
                continue
            doi = _strip(str(entry.get("doi") or "")).lower()
            if doi:
                index.setdefault(doi, []).append(key)
        _doi_index = (meta, index)
    return _doi_index[1]


def resolve_keys(paper: str, keys: list[str]) -> list[str]:
    """Ordered, unique attachment keys for a request: the explicit ``keys`` that
    are keys, then those ``paper`` stands for (an attachment key, the attachment
    keys of a parent item key, or the attachment keys carrying a DOI)."""
    out: list[str] = []

    def add(key: str) -> None:
        if key not in out:
            out.append(key)

    for key in keys or []:
        if _KEY_RE.fullmatch(key or ""):
            add(key)
    meta = zotero_citations._load()
    ident = _strip(paper)
    if _KEY_RE.fullmatch(ident):
        add(ident)
        for key, entry in meta.items():
            if isinstance(entry, dict) and entry.get("item_key") == ident:
                add(key)
    elif ident:
        for key in _by_doi(meta).get(ident.lower(), []):
            add(key)
    return out[:MAX_KEYS]


def pdf_path(key: str) -> Path | None:
    """The PDF of an attachment key inside the storage directory, or None.

    The metadata's file name when that file exists, else the first ``*.pdf`` of
    the key's directory; a file whose real path leaves the storage directory (a
    symlink out) does not count.
    """
    root = storage_dir()
    if root is None or not _KEY_RE.fullmatch(key or ""):
        return None
    try:
        real_root = root.resolve()
    except OSError:
        return None
    folder = real_root / key
    entry = zotero_citations._load().get(key)
    named = os.path.basename(str((entry or {}).get("filename") or ""))
    candidates = [folder / named] if named.lower().endswith(".pdf") else []
    try:
        with os.scandir(folder) as it:
            candidates += [
                folder / n
                for n in sorted(e.name for e in it)
                if n.lower().endswith(".pdf")
            ]
    except OSError:
        pass
    for c in candidates:
        try:
            real = c.resolve()
        except OSError:
            continue
        if (
            real.suffix.lower() == ".pdf"
            and real.is_file()
            and real.is_relative_to(real_root)
        ):
            return real
    return None


async def kb_keys(rag) -> set[str]:
    """Attachment keys of the processed documents; empty when they cannot be read."""
    try:
        return await zotero_struct._kb_keys(rag)
    except Exception:
        return set()


def pick_pdf(keys: list[str], kb: set[str]) -> tuple[str, Path] | None:
    """The first key that has a PDF, keys of processed documents first."""
    for key in [k for k in keys if k in kb] + [k for k in keys if k not in kb]:
        path = pdf_path(key)
        if path is not None:
            return key, path
    return None


def held_keys(keys: list[str]) -> list[str]:
    """The keys with a ``<KEY>__*.md`` file in the hold directory (the process
    that releases them takes only ``*.md``)."""
    folder = hold_dir()
    if folder is None or not keys:
        return []
    try:
        with os.scandir(folder) as it:
            present = {
                e.name.split("__", 1)[0]
                for e in it
                if "__" in e.name and e.name.endswith(".md")
            }
    except OSError:
        return []
    return [k for k in keys if k in present]


def _read_listed(f) -> tuple[str, set[str]]:
    """The text of an open release-first file and the keys it lists: blank and
    ``#`` lines and anything that is not a key are skipped."""
    text = f.read()
    return text, {
        s for line in text.splitlines() if (s := line.strip()) and _KEY_RE.fullmatch(s)
    }


def _open_release_first(path: Path, mode: str):
    # Undecodable bytes (a comment in another encoding) become U+FFFD, in a
    # line that is not a key anyway, instead of failing the request.
    return open(path, mode, encoding="utf-8", errors="replace")


def queued_keys() -> set[str]:
    """The keys listed in the release-first file."""
    path = release_first_file()
    if path is None:
        return set()
    try:
        with _open_release_first(path, "r") as f:
            return _read_listed(f)[1]
    except OSError:
        return set()


def queue_keys(keys: list[str]) -> tuple[list[str], list[str]]:
    """Append the keys the release-first file does not list yet, under an
    exclusive lock and re-reading the file inside it. Returns (appended,
    already listed)."""
    path = release_first_file()
    if path is None:
        raise OSError("no release-first file configured")
    appended: list[str] = []
    already: list[str] = []
    with _open_release_first(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            text, listed = _read_listed(f)
            for key in keys:
                if key in listed or key in appended:
                    already.append(key)
                else:
                    appended.append(key)
            if appended:
                prefix = "\n" if text and not text.endswith("\n") else ""
                f.write(prefix + "".join(k + "\n" for k in appended))
                f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    return appended, already


def _input_has(rag, keys: list[str]) -> bool:
    """Whether a ``<KEY>__*`` file sits in the server's input directory (or the
    workspace's subdirectory of it)."""
    base = Path(os.environ.get("INPUT_DIR") or DEFAULT_INPUT_DIR)
    workspace = getattr(rag, "workspace", "") or ""
    wanted = set(keys)
    for folder in (base, base / workspace) if workspace else (base,):
        try:
            with os.scandir(folder) as it:
                if any(
                    "__" in e.name and e.name.split("__", 1)[0] in wanted for e in it
                ):
                    return True
        except OSError:
            continue
    return False


async def _open_statuses(rag, keys: list[str]) -> set[str]:
    """Document statuses (other than processed) of the documents of ``keys``;
    empty when they cannot be read."""
    try:
        doc_status = getattr(rag, "doc_status", None)
        db = getattr(doc_status, "db", None)
        if db is None or not callable(getattr(db, "query", None)):
            return set()
        workspace = getattr(doc_status, "workspace", None) or "default"
        rows = await db.query(
            _SQL_OPEN_DOCUMENTS, [workspace, "processed"], multirows=True
        )
        wanted = set(keys)
        return {
            str(r["status"])
            for r in rows or []
            if zotero_citations.zotero_key(r["file_path"]) in wanted
        }
    except Exception as e:
        logger.warning(f"zotero_files: cannot read the document status: {e}")
        return set()


async def kb_status(rag, paper: str, keys: list[str]) -> dict:
    """What can be done about a paper: see ``GET /graph/papers/kb_status``."""
    resolved = resolve_keys(paper, keys)
    meta = zotero_citations._load()
    doi = paper_doi(paper) or next(
        (
            str(d).strip()
            for k in resolved
            if (d := (meta.get(k) or {}).get("doi")) and str(d).strip()
        ),
        None,
    )
    kb = await kb_keys(rag)
    statuses = await _open_statuses(rag, resolved)
    held = held_keys(resolved)
    queued = queued_keys()
    has_pdf = any(pdf_path(k) is not None for k in resolved)
    if any(k in kb for k in resolved):
        state = "in_kb"
    elif statuses & _INGESTING or _input_has(rag, resolved):
        state = "ingesting"
    elif any(k in queued for k in held):
        state = "queued"
    elif held:
        state = "held"
    elif "failed" in statuses:
        state = "failed"
    elif has_pdf:
        state = "pdf_not_held"
    else:
        state = "no_pdf"
    return {
        "keys": resolved,
        "doi": doi or None,
        "state": state,
        "held_keys": held,
        "pdf": has_pdf,
        "can_queue": state == "held" and release_first_file() is not None,
        "upload": zotero_add.upload_enabled(),
    }
