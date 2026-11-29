"""The paper file routes: a paper's PDF from Zotero's storage directory, the
state of a paper that is not in the knowledge base, and the release-first queue
(lightrag/zotero_files.py, GET /graph/papers/file, GET /graph/papers/kb_status,
POST /graph/papers/ingest_next). Fixtures are invented.
"""

import importlib
import json
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import lightrag.zotero_citations as zc
import lightrag.zotero_files as zf

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_graph_routes = importlib.import_module("lightrag.api.routers.graph_routes")
sys.argv = _original_argv

pytestmark = pytest.mark.offline

META = {
    "AAAA0001": {
        "title": "Mascon leakage",
        "doi": "10.1234/AbC",
        "item_key": "ITEM0001",
        "filename": "Okafor 2019.pdf",
    },
    "AAAA0002": {
        "title": "Mascon leakage",
        "doi": "10.1234/abc",
        "item_key": "ITEM0001",
    },
    "BBBB0003": {"title": "Other", "doi": "10.9/z", "item_key": "ITEM0002"},
    "CCCC0004": {"title": "No doi", "item_key": "ITEM0003"},
}

_HEADERS = {"X-API-Key": "test-key"}
_PDF = b"%PDF-1.4 invented"


class _DB:
    def __init__(self, rows):
        self.rows = rows

    async def query(self, sql, params=None, multirows=False):
        assert multirows and params[1] == "processed"
        return self.rows


class _Rag:
    """A document-status storage that lists the given non-processed documents."""

    def __init__(self, rows=(), workspace=""):
        self.workspace = workspace
        self.doc_status = type("S", (), {"db": _DB(list(rows)), "workspace": "ws"})()


@pytest.fixture
def library(tmp_path, monkeypatch):
    meta_path = tmp_path / "zotero_metadata.json"
    meta_path.write_text(json.dumps(META), encoding="utf-8")
    saved = zc.METADATA_PATH
    zc.METADATA_PATH = str(meta_path)
    zc._meta, zc._mtime, zc._next_stat, zc._warned = {}, None, 0.0, False
    zf._doi_index = None
    for name in (
        zf.STORAGE_ENV,
        zf.HOLD_ENV,
        zf.RELEASE_FIRST_ENV,
        "ZOTERO_SQLITE",
        "ZOTERO_UPLOAD",
        "INPUT_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("INPUT_DIR", str(tmp_path / "inputs"))

    async def no_kb(rag):
        return set()

    monkeypatch.setattr(zf.zotero_struct, "_kb_keys", no_kb)
    yield tmp_path
    zc.METADATA_PATH = saved
    zc._meta, zc._mtime, zc._next_stat, zc._warned = {}, None, 0.0, False
    zf._doi_index = None


@pytest.fixture
def storage(library, monkeypatch):
    root = library / "storage"
    root.mkdir()
    monkeypatch.setenv(zf.STORAGE_ENV, str(root))
    return root


def _pdf(root, key, name):
    (root / key).mkdir(exist_ok=True)
    (root / key / name).write_bytes(_PDF)
    return root / key / name


def _client(rag=None):
    app = FastAPI()
    app.include_router(
        _graph_routes.create_graph_routes(rag or _Rag(), api_key="test-key")
    )
    return TestClient(app)


# -- key resolution ----------------------------------------------------------


@pytest.mark.parametrize(
    "paper",
    [
        "10.1234/abc",
        "10.1234/ABC",
        "doi:10.1234/Abc",
        "DOI: 10.1234/abc",
        "https://doi.org/10.1234/abc",
        "https://dx.doi.org/10.1234/ABC",
        " 10.1234/abc ",
    ],
)
def test_doi_matches_every_attachment_whatever_the_case_or_prefix(library, paper):
    assert zf.resolve_keys(paper, []) == ["AAAA0001", "AAAA0002"]


def test_zot_prefix_is_stripped_and_a_parent_key_gives_its_attachments(library):
    assert zf.resolve_keys("zot:BBBB0003", []) == ["BBBB0003"]
    assert zf.resolve_keys("zot:ITEM0001", []) == ["ITEM0001", "AAAA0001", "AAAA0002"]


def test_explicit_keys_come_first_and_only_real_keys_count(library):
    got = zf.resolve_keys(
        "10.1234/abc", ["BBBB0003", "bbbb0003", "../x", "AAAA0002", "BBBB0003", ""]
    )
    assert got == ["BBBB0003", "AAAA0002", "AAAA0001"]


@pytest.mark.parametrize("paper", ["", "10.404/none", "zot:", "not a doi"])
def test_an_unknown_paper_has_no_keys(library, paper):
    assert zf.resolve_keys(paper, []) == []


def test_doi_index_is_rebuilt_when_the_metadata_reloads(library):
    assert zf.resolve_keys("10.9/new", []) == []
    meta = {**META, "DDDD0005": {"doi": "10.9/NEW"}}
    (library / "zotero_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    zc._next_stat = 0.0
    zc._mtime = None
    assert zf.resolve_keys("10.9/new", []) == ["DDDD0005"]


# -- locating the PDF --------------------------------------------------------


def test_storage_falls_back_to_the_directory_beside_the_sqlite(library, monkeypatch):
    assert zf.storage_dir() is None
    monkeypatch.setenv("ZOTERO_SQLITE", "~/lib/zotero.sqlite")
    assert str(zf.storage_dir()).endswith("/lib/storage")
    monkeypatch.setenv(zf.STORAGE_ENV, "/data/storage")
    assert str(zf.storage_dir()) == "/data/storage"


def test_pdf_named_by_the_metadata_wins_over_the_first_pdf(storage):
    _pdf(storage, "AAAA0001", "A first.pdf")
    wanted = _pdf(storage, "AAAA0001", "Okafor 2019.pdf")
    assert zf.pdf_path("AAAA0001") == wanted.resolve()


def test_without_the_named_file_the_first_pdf_in_sorted_order_is_used(storage):
    (storage / "AAAA0001").mkdir()
    (storage / "AAAA0001" / "notes.txt").write_text("x")
    _pdf(storage, "AAAA0001", "b.PDF")
    first = _pdf(storage, "AAAA0001", "a.pdf")
    assert zf.pdf_path("AAAA0001") == first.resolve()
    assert zf.pdf_path("AAAA0002") is None


def test_a_metadata_name_with_a_path_is_cut_to_its_base_name(storage, library):
    secret = library / "secret.pdf"
    secret.write_bytes(_PDF)
    meta = {"AAAA0001": {"filename": "../../secret.pdf"}}
    (library / "zotero_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    zc._next_stat, zc._mtime = 0.0, None
    (storage / "AAAA0001").mkdir()
    assert zf.pdf_path("AAAA0001") is None


@pytest.mark.parametrize("key", ["../x", "..", "aaaa0001", "AAAA00011", "", "AAAA/001"])
def test_a_key_that_is_not_a_key_is_rejected(storage, library, key):
    _pdf(library, "x", "a.pdf")
    assert zf.pdf_path(key) is None


def test_a_symlink_leaving_the_storage_directory_is_rejected(storage, library):
    outside = library / "outside"
    outside.mkdir()
    (outside / "leak.pdf").write_bytes(_PDF)
    (storage / "AAAA0001").mkdir()
    (storage / "AAAA0001" / "Okafor 2019.pdf").symlink_to(outside / "leak.pdf")
    (storage / "BBBB0003").symlink_to(outside, target_is_directory=True)
    assert zf.pdf_path("AAAA0001") is None
    assert zf.pdf_path("BBBB0003") is None
    inside = _pdf(storage, "CCCC0004", "real.pdf")
    (storage / "AAAA0001" / "alias.pdf").symlink_to(inside)
    assert zf.pdf_path("AAAA0001") == inside.resolve()


def test_a_key_with_a_trailing_newline_is_not_a_key(storage):
    _pdf(storage, "AAAA0001", "a.pdf")
    assert zf.pdf_path("AAAA0001\n") is None
    assert zf.resolve_keys("", ["AAAA0001\n"]) == []
    assert zf.resolve_keys("", ["AAAA0001"]) == ["AAAA0001"]


def test_a_pdf_name_that_resolves_to_another_file_type_is_not_served(storage):
    (storage / "AAAA0001").mkdir()
    (storage / "AAAA0001" / "notes.txt").write_text("not a pdf")
    (storage / "AAAA0001" / "Okafor 2019.pdf").symlink_to(
        storage / "AAAA0001" / "notes.txt"
    )
    assert zf.pdf_path("AAAA0001") is None


def test_no_storage_means_no_pdf(library):
    assert zf.pdf_path("AAAA0001") is None


def test_a_copy_in_the_knowledge_base_is_preferred(storage):
    first = _pdf(storage, "AAAA0001", "one.pdf")
    second = _pdf(storage, "AAAA0002", "two.pdf")
    keys = ["AAAA0001", "AAAA0002"]
    assert zf.pick_pdf(keys, set()) == ("AAAA0001", first.resolve())
    assert zf.pick_pdf(keys, {"AAAA0002"}) == ("AAAA0002", second.resolve())
    assert zf.pick_pdf(["BBBB0003"], {"BBBB0003"}) is None


# -- GET /graph/papers/file --------------------------------------------------


def test_file_route_serves_the_pdf_inline_with_its_key(storage):
    _pdf(storage, "AAAA0002", "Okafor – 2019.pdf")
    r = _client().get(
        "/graph/papers/file", params={"paper": "10.1234/abc"}, headers=_HEADERS
    )
    assert r.status_code == 200 and r.content == _PDF
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["x-paper-key"] == "AAAA0002"
    disposition = r.headers["content-disposition"]
    assert disposition.startswith("inline;") and "Okafor" in disposition


def test_file_route_takes_keys_without_a_paper_and_prefers_the_kb_copy(
    storage, monkeypatch
):
    _pdf(storage, "AAAA0001", "one.pdf")
    _pdf(storage, "AAAA0002", "two.pdf")

    async def kb(rag):
        return {"AAAA0002"}

    monkeypatch.setattr(zf.zotero_struct, "_kb_keys", kb)
    r = _client().get("/graph/papers/file?key=AAAA0001&key=AAAA0002", headers=_HEADERS)
    assert r.status_code == 200 and r.headers["x-paper-key"] == "AAAA0002"
    assert r.headers["content-disposition"] == 'inline; filename="two.pdf"'


def test_file_route_404_400_501_and_auth(storage, library, monkeypatch):
    client = _client()
    r = client.get("/graph/papers/file?paper=10.404/none", headers=_HEADERS)
    assert r.status_code == 404 and r.json() == {"detail": "no_pdf"}
    assert client.get("/graph/papers/file", headers=_HEADERS).status_code == 400
    assert client.get("/graph/papers/file?paper=10.1234/abc").status_code in (401, 403)
    too_many = "&".join(["key=AAAA0001"] * (zf.MAX_KEYS + 1))
    assert (
        client.get(f"/graph/papers/file?{too_many}", headers=_HEADERS).status_code
        == 422
    )
    monkeypatch.delenv(zf.STORAGE_ENV)
    r = client.get("/graph/papers/file?paper=10.1234/abc", headers=_HEADERS)
    assert r.status_code == 501


def test_file_route_never_serves_a_traversal_key(storage, library):
    (library / "x.pdf").write_bytes(_PDF)
    r = _client().get("/graph/papers/file?key=../x", headers=_HEADERS)
    assert r.status_code == 404


# -- the release-first queue -------------------------------------------------


@pytest.fixture
def release(library, monkeypatch):
    path = library / "release_first.txt"
    monkeypatch.setenv(zf.RELEASE_FIRST_ENV, str(path))
    return path


def test_queue_keys_is_idempotent(release):
    assert zf.queue_keys(["AAAA0001", "BBBB0003"]) == (["AAAA0001", "BBBB0003"], [])
    assert zf.queue_keys(["BBBB0003", "CCCC0004", "CCCC0004"]) == (
        ["CCCC0004"],
        ["BBBB0003", "CCCC0004"],
    )
    assert release.read_text() == "AAAA0001\nBBBB0003\nCCCC0004\n"


def test_queue_keys_starts_a_new_line_after_a_file_without_a_trailing_newline(release):
    release.write_text("# first wave\nAAAA0001")
    assert zf.queue_keys(["AAAA0001", "BBBB0003"]) == (["BBBB0003"], ["AAAA0001"])
    assert release.read_text() == "# first wave\nAAAA0001\nBBBB0003\n"
    assert zf.queued_keys() == {"AAAA0001", "BBBB0003"}


def test_queue_keys_creates_the_file_and_writes_nothing_for_known_keys(release):
    assert not release.exists()
    zf.queue_keys(["AAAA0001"])
    before = release.read_text()
    assert zf.queue_keys(["AAAA0001"]) == ([], ["AAAA0001"])
    assert release.read_text() == before


def test_queued_keys_skips_blank_and_comment_lines(release):
    release.write_text("\n  AAAA0001  \n# BBBB0003\n\nCCCC0004\n")
    assert zf.queued_keys() == {"AAAA0001", "CCCC0004"}


def test_held_keys_need_a_prefix_match_in_the_hold_directory(library, monkeypatch):
    hold = library / "hold"
    hold.mkdir()
    monkeypatch.setenv(zf.HOLD_ENV, str(hold))
    (hold / "AAAA0001__mascon.md").write_text("x")
    (hold / "AAAA0002.md").write_text("x")
    (hold / "XAAAA0003__y.md").write_text("x")
    assert zf.held_keys(["AAAA0001", "AAAA0002", "AAAA0003"]) == ["AAAA0001"]
    monkeypatch.delenv(zf.HOLD_ENV)
    assert zf.held_keys(["AAAA0001"]) == []


def test_only_markdown_files_of_the_hold_directory_count_as_held(library, monkeypatch):
    hold = library / "hold"
    hold.mkdir()
    monkeypatch.setenv(zf.HOLD_ENV, str(hold))
    (hold / "AAAA0001__mascon.md.tmp").write_text("x")
    (hold / "AAAA0002__notes.txt").write_text("x")
    (hold / "BBBB0003__ok.md").write_text("x")
    assert zf.held_keys(["AAAA0001", "AAAA0002", "BBBB0003"]) == ["BBBB0003"]


def test_a_release_file_with_undecodable_bytes_still_lists_and_takes_keys(release):
    release.write_bytes(b"# caf\xe9 first wave\nAAAA0001\nnot a key\n")
    assert zf.queued_keys() == {"AAAA0001"}
    assert zf.queue_keys(["AAAA0001", "BBBB0003"]) == (["BBBB0003"], ["AAAA0001"])
    assert zf.queued_keys() == {"AAAA0001", "BBBB0003"}


# -- GET /graph/papers/kb_status and POST /graph/papers/ingest_next ----------


@pytest.fixture
def desk(library, monkeypatch):
    """Storage, hold directory, release-first file and input directory."""
    storage = library / "storage"
    storage.mkdir()
    hold = library / "hold"
    hold.mkdir()
    (library / "inputs").mkdir()
    monkeypatch.setenv(zf.STORAGE_ENV, str(storage))
    monkeypatch.setenv(zf.HOLD_ENV, str(hold))
    monkeypatch.setenv(zf.RELEASE_FIRST_ENV, str(library / "release_first.txt"))
    return library


def _state(rag=None, paper="10.1234/abc"):
    r = _client(rag).get(
        "/graph/papers/kb_status", params={"paper": paper}, headers=_HEADERS
    )
    assert r.status_code == 200
    return r.json()


def test_state_no_pdf_then_pdf_not_held_then_held_then_queued(desk):
    got = _state()
    assert got["state"] == "no_pdf" and got["pdf"] is False
    assert got["keys"] == ["AAAA0001", "AAAA0002"] and got["doi"] == "10.1234/abc"
    assert got["can_queue"] is False and got["upload"] is False
    _pdf(desk / "storage", "AAAA0002", "a.pdf")
    assert _state()["state"] == "pdf_not_held" and _state()["pdf"] is True
    (desk / "hold" / "AAAA0002__mascon.md").write_text("x")
    got = _state()
    assert got["state"] == "held" and got["held_keys"] == ["AAAA0002"]
    assert got["can_queue"] is True
    zf.queue_keys(["AAAA0002"])
    got = _state()
    assert got["state"] == "queued" and got["can_queue"] is False


def test_state_ingesting_from_the_document_status_or_the_input_directory(desk):
    (desk / "hold" / "AAAA0001__m.md").write_text("x")
    for status in ("pending", "parsing", "analyzing", "processing", "preprocessed"):
        rag = _Rag([{"file_path": "AAAA0001__m.md", "status": status}])
        assert _state(rag)["state"] == "ingesting"
    other = _Rag([{"file_path": "BBBB0003__m.md", "status": "pending"}])
    assert _state(other)["state"] == "held"
    (desk / "inputs" / "AAAA0002__m.md").write_text("x")
    assert _state()["state"] == "ingesting"


def test_state_failed_comes_after_held_and_before_pdf_not_held(desk):
    failed = _Rag([{"file_path": "rag/AAAA0001__m.md", "status": "failed"}])
    _pdf(desk / "storage", "AAAA0001", "a.pdf")
    assert _state(failed)["state"] == "failed"
    (desk / "hold" / "AAAA0001__m.md").write_text("x")
    assert _state(failed)["state"] == "held"


def test_state_in_kb_beats_everything(desk, monkeypatch):
    async def kb(rag):
        return {"AAAA0001"}

    monkeypatch.setattr(zf.zotero_struct, "_kb_keys", kb)
    (desk / "hold" / "AAAA0001__m.md").write_text("x")
    zf.queue_keys(["AAAA0001"])
    rag = _Rag([{"file_path": "AAAA0002__m.md", "status": "pending"}])
    assert _state(rag)["state"] == "in_kb"


def test_state_with_a_latin1_release_file_is_still_answered(desk):
    (desk / "hold" / "AAAA0001__m.md").write_text("x")
    (desk / "release_first.txt").write_bytes(b"# caf\xe9\nAAAA0001\n")
    assert _state()["state"] == "queued"


def test_state_ingesting_from_the_workspace_subdirectory_of_the_input_directory(desk):
    (desk / "inputs" / "ws").mkdir()
    (desk / "inputs" / "ws" / "AAAA0002__m.md").write_text("x")
    assert _state()["state"] == "no_pdf"
    assert _state(_Rag(workspace="ws"))["state"] == "ingesting"
    assert _state(_Rag(workspace="other"))["state"] == "no_pdf"


def test_state_survives_an_unreadable_document_status(desk):
    class _Broken(_Rag):
        def __init__(self):
            super().__init__()
            self.doc_status.db.query = self._boom

        async def _boom(self, *a, **k):
            raise RuntimeError("down")

    assert _state(_Broken())["state"] == "no_pdf"
    assert _state(object())["state"] == "no_pdf"


def test_state_takes_the_doi_from_the_first_key_and_reports_the_upload_switch(
    desk, monkeypatch
):
    monkeypatch.setenv("ZOTERO_UPLOAD", "true")
    got = _state(paper="zot:ITEM0001")
    assert got["doi"] == "10.1234/AbC" and got["upload"] is True
    got = _client().get("/graph/papers/kb_status?key=CCCC0004", headers=_HEADERS).json()
    assert got["doi"] is None and got["keys"] == ["CCCC0004"]


def test_ingest_next_queues_held_keys_once(desk):
    (desk / "hold" / "AAAA0001__m.md").write_text("x")
    client = _client()
    body = {"paper": "10.1234/abc", "keys": []}
    r = client.post("/graph/papers/ingest_next", json=body, headers=_HEADERS)
    assert r.status_code == 200
    assert r.json() == {"queued": ["AAAA0001"], "already": [], "state": "queued"}
    r = client.post("/graph/papers/ingest_next", json=body, headers=_HEADERS)
    assert r.json() == {"queued": [], "already": ["AAAA0001"], "state": "queued"}
    assert (desk / "release_first.txt").read_text() == "AAAA0001\n"


def test_ingest_next_409_names_the_state_when_nothing_is_held(desk):
    client = _client()
    r = client.post(
        "/graph/papers/ingest_next", json={"paper": "10.1234/abc"}, headers=_HEADERS
    )
    assert r.status_code == 409 and r.json() == {"detail": "no_pdf"}
    _pdf(desk / "storage", "AAAA0001", "a.pdf")
    r = client.post(
        "/graph/papers/ingest_next", json={"keys": ["AAAA0001"]}, headers=_HEADERS
    )
    assert r.status_code == 409 and r.json() == {"detail": "pdf_not_held"}
    assert not (desk / "release_first.txt").exists()


def test_ingest_next_501_without_the_hold_directory_or_the_file_and_auth(
    desk, monkeypatch
):
    client = _client()
    assert client.post("/graph/papers/ingest_next", json={}).status_code in (401, 403)
    monkeypatch.delenv(zf.RELEASE_FIRST_ENV)
    r = client.post("/graph/papers/ingest_next", json={}, headers=_HEADERS)
    assert r.status_code == 501
    monkeypatch.setenv(zf.RELEASE_FIRST_ENV, str(desk / "r.txt"))
    monkeypatch.delenv(zf.HOLD_ENV)
    r = client.post("/graph/papers/ingest_next", json={}, headers=_HEADERS)
    assert r.status_code == 501
