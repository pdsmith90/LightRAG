"""
This module contains all graph-related routes for the LightRAG API.
"""

from typing import Optional, Dict, Any, Literal
import traceback
from fastapi import APIRouter, Depends, Query, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from lightrag import zotero_citations, zotero_files, zotero_papers, zotero_struct
from lightrag.base import DeletionResult
from lightrag.exceptions import (
    AdminWriteHoldExceededError,
    PipelineReservationConflictError,
)
from lightrag.utils import logger
from lightrag.utils_graph import resolve_entity_name_for_lookup
from ..utils_api import get_combined_auth_dependency, internal_server_error
from .document_routes import check_pipeline_busy_or_raise


def _gate_refusal_to_http(exc: PipelineReservationConflictError) -> HTTPException:
    """Map a core-level admin-write gate refusal to the HTTP status it means.

    ``LightRAG._admin_write_gate`` raises
    ``AdminWriteGateRefusedError`` -- a ``PipelineReservationConflictError`` --
    when an admin write cannot proceed: another admin write held the workspace
    admin lock past its acquire timeout, or the pipeline holds ``busy`` /
    ``scanning``. Both are bounded windows the client should retry (409), told
    apart by the stable leading phrase of the ``detail`` text
    (``ADMIN_WRITE_LOCK_BUSY_PREFIX`` vs ``ADMIN_WRITE_PIPELINE_BUSY_PREFIX`` in
    ``lightrag.exceptions``); a workspace fenced for recovery is 503, as in
    ``check_pipeline_busy_or_raise``. The message is the gate's own wording,
    which names no internal paths or hosts.
    """
    return HTTPException(
        status_code=503 if exc.recovery_required else 409, detail=str(exc)
    )


def _hold_exceeded_to_http(
    exc: AdminWriteHoldExceededError, context: str
) -> HTTPException:
    """Map the admin-write hold ceiling's expiry to an ACTIONABLE HTTP 500.

    ``AdminWriteHoldExceededError`` is a ``TimeoutError``, so it is not a
    ``PipelineReservationConflictError`` and the generic ``except Exception``
    below would otherwise route it through ``internal_server_error`` -- whose
    body is a generic message plus a correlation id, by design. That would drop
    the one thing the caller has to act on: whether the storage commit was
    allowed to finish, and that the object must be re-read before the edit is
    retried. A client does not read server logs, so a blind retry into "entity
    already exists" or a re-applied edit is exactly what it would do next.

    500, not 503 or 504: the operation failed loud, and a
    retry-suggesting status is the wrong signal for a write that may already be
    durable.

    Exposing the message is safe and is not the CWE-209 case
    ``internal_server_error`` guards: this text is entirely self-authored --
    the operation name, the ceiling in seconds, the environment variable that
    sets it, and what to do next -- and names no host, path, credential or
    query. The 400 and 409 paths in this module already pass self-authored
    messages through the same way. The full exception is still logged
    server-side by the caller.
    """
    logger.error(f"Admin-write hold ceiling exceeded {context}: {exc}")
    return HTTPException(status_code=500, detail=str(exc))


def _failed_deletion_status(result: DeletionResult) -> int:
    """HTTP status for a ``fail`` deletion: 400 when it was refused on its
    arguments (the helper says so through ``status_code``), else 500."""
    return 400 if result.status_code == 400 else 500


def _require_nonempty_entity_name(entity_name: str) -> str:
    """Strip and reject blank names so create/update match delete routes."""
    if not entity_name or not entity_name.strip():
        raise ValueError("Entity name cannot be empty")
    return entity_name.strip()


class EntityUpdateRequest(BaseModel):
    entity_name: str
    updated_data: Dict[str, Any]
    allow_rename: bool = False
    allow_merge: bool = False

    @field_validator("entity_name", mode="after")
    @classmethod
    def validate_entity_name(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)

    @model_validator(mode="after")
    def validate_rename_target_name(self) -> "EntityUpdateRequest":
        # Rename payloads put the new name in updated_data["entity_name"].
        if "entity_name" not in self.updated_data:
            return self
        new_name = self.updated_data["entity_name"]
        if not isinstance(new_name, str):
            raise ValueError("Entity name cannot be empty")
        self.updated_data["entity_name"] = _require_nonempty_entity_name(new_name)
        return self


class RelationUpdateRequest(BaseModel):
    source_id: str
    target_id: str
    updated_data: Dict[str, Any]

    @field_validator("source_id", "target_id", mode="after")
    @classmethod
    def validate_endpoint_names(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)


class EntityMergeRequest(BaseModel):
    entities_to_change: list[str] = Field(
        ...,
        description="List of entity names to be merged and deleted. These are typically duplicate or misspelled entities.",
        min_length=1,
        examples=[["Elon Msk", "Ellon Musk"]],
    )
    entity_to_change_into: str = Field(
        ...,
        description="Target entity name that will receive all relationships from the source entities. An existing entity is preserved and merged; a missing target is created.",
        min_length=1,
        examples=["Elon Musk"],
    )

    @field_validator("entities_to_change", mode="after")
    @classmethod
    def validate_entities_to_change(cls, entities: list[str]) -> list[str]:
        return [_require_nonempty_entity_name(name) for name in entities]

    @field_validator("entity_to_change_into", mode="after")
    @classmethod
    def validate_entity_to_change_into(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)


class EntityCreateRequest(BaseModel):
    entity_name: str = Field(
        ...,
        description="Unique name for the new entity",
        min_length=1,
        examples=["Tesla"],
    )
    entity_data: Dict[str, Any] = Field(
        ...,
        description="Dictionary containing entity properties. Common fields include 'description' and 'entity_type'.",
        examples=[
            {
                "description": "Electric vehicle manufacturer",
                "entity_type": "ORGANIZATION",
            }
        ],
    )

    @field_validator("entity_name", mode="after")
    @classmethod
    def validate_entity_name(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)


class DeleteEntityRequest(BaseModel):
    entity_name: str = Field(..., description="The name of the entity to delete.")

    @field_validator("entity_name", mode="after")
    @classmethod
    def validate_entity_name(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)


class DeleteRelationRequest(BaseModel):
    source_entity: str = Field(..., description="The name of the source entity.")
    target_entity: str = Field(..., description="The name of the target entity.")

    @field_validator("source_entity", "target_entity", mode="after")
    @classmethod
    def validate_entity_names(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)


class RelationCreateRequest(BaseModel):
    source_entity: str = Field(
        ...,
        description="Name of the source entity. This entity must already exist in the knowledge graph.",
        min_length=1,
        examples=["Elon Musk"],
    )
    target_entity: str = Field(
        ...,
        description="Name of the target entity. This entity must already exist in the knowledge graph.",
        min_length=1,
        examples=["Tesla"],
    )
    relation_data: Dict[str, Any] = Field(
        ...,
        description=(
            "Relationship properties. Weight is the distinct-source evidence "
            "floor plus an optional boost and cannot be below the number of "
            "distinct real source_id values. Omit source_id for a source-less "
            "non-negative fractional weight."
        ),
        examples=[
            {
                "description": "Elon Musk is the CEO of Tesla",
                "keywords": "CEO, founder",
                "weight": 1.0,
            }
        ],
    )

    @field_validator("source_entity", "target_entity", mode="after")
    @classmethod
    def validate_entity_names(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)


class SourceLabelsRequest(BaseModel):
    file_paths: list[str] = Field(..., max_length=500)


# Fork: every answer of the paper search and passages routes carries this, so a
# client can tell a server with folded search, keys= and /graph/papers/passages
# from an older one.
_PAPER_SEARCH_HEADERS = {"X-Paper-Search": "2"}


def _marked(exc: HTTPException) -> HTTPException:
    exc.headers = {**(exc.headers or {}), **_PAPER_SEARCH_HEADERS}
    return exc


class PaperPassagesRequest(BaseModel):
    keys: list[str] = Field(
        ...,
        min_length=1,
        max_length=zotero_papers.MAX_PASSAGE_KEYS,
        description="Zotero storage keys of the copies of ONE work",
    )
    question: str = Field(..., min_length=1)
    top_n: int = Field(3, ge=1, le=8)

    @field_validator("keys", mode="after")
    @classmethod
    def validate_keys(cls, keys: list[str]) -> list[str]:
        keys = [k.strip().upper() for k in keys]
        if not all(zotero_papers._KEY_RE.match(k) for k in keys):
            raise ValueError("keys must be 8-character Zotero storage keys")
        return keys

    @field_validator("question", mode="after")
    @classmethod
    def validate_question(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("question cannot be empty")
        return question.strip()


class IngestNextRequest(BaseModel):
    paper: str = Field("", max_length=300)
    keys: list[str] = Field(default_factory=list, max_length=zotero_files.MAX_KEYS)


def _struct_unavailable(exc: zotero_struct.Unavailable) -> HTTPException:
    """501, as for a storage that lacks a capability: the paper structure is
    off, the document-status storage is not PostgreSQL, or the schema is
    missing. The message is self-authored and names no host or path."""
    return HTTPException(
        status_code=501, detail=f"Paper structure is not available: {exc}"
    )


def create_graph_routes(rag, api_key: Optional[str] = None):
    # Fresh router per call. A module-level instance would accumulate
    # duplicate routes when the factory is invoked more than once in the
    # same process (e.g. across tests), which triggers FastAPI's
    # "Duplicate Operation ID" warnings.
    router = APIRouter(tags=["graph"])

    combined_auth = get_combined_auth_dependency(api_key)

    @router.get("/graph/label/list", dependencies=[Depends(combined_auth)])
    async def get_graph_labels():
        """
        Get all graph labels

        Returns:
            List[str]: List of graph labels
        """
        try:
            return await rag.get_graph_labels()
        except Exception as e:
            logger.error(f"Error getting graph labels: {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.get("/graph/label/popular", dependencies=[Depends(combined_auth)])
    async def get_popular_labels(
        limit: int = Query(
            300, description="Maximum number of popular labels to return", ge=1, le=1000
        ),
    ):
        """
        Get popular labels by node degree (most connected entities)

        Args:
            limit (int): Maximum number of labels to return (default: 300, max: 1000)

        Returns:
            List[str]: List of popular labels sorted by degree (highest first)
        """
        try:
            return await rag.chunk_entity_relation_graph.get_popular_labels(limit)
        except Exception as e:
            logger.error(f"Error getting popular labels: {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.get("/graph/label/search", dependencies=[Depends(combined_auth)])
    async def search_labels(
        q: str = Query(..., description="Search query string"),
        limit: int = Query(
            50, description="Maximum number of search results to return", ge=1, le=100
        ),
    ):
        """
        Search labels with fuzzy matching

        Args:
            q (str): Search query string
            limit (int): Maximum number of results to return (default: 50, max: 100)

        Returns:
            List[str]: List of matching labels sorted by relevance
        """
        try:
            return await rag.chunk_entity_relation_graph.search_labels(q, limit)
        except Exception as e:
            logger.error(f"Error searching labels with query '{q}': {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.get("/graphs", dependencies=[Depends(combined_auth)])
    async def get_knowledge_graph(
        label: str = Query(..., description="Label to get knowledge graph for"),
        max_depth: int = Query(3, description="Maximum depth of graph", ge=1),
        max_nodes: int = Query(1000, description="Maximum nodes to return", ge=1),
    ):
        """
        Retrieve a connected subgraph of nodes where the label includes the specified label.
        When reducing the number of nodes, the prioritization criteria are as follows:
            1. Hops(path) to the staring node take precedence
            2. Followed by the degree of the nodes

        Args:
            label (str): Label of the starting node
            max_depth (int, optional): Maximum depth of the subgraph,Defaults to 3
            max_nodes: Maxiumu nodes to return

        Returns:
            Dict[str, List[str]]: Knowledge graph for label
        """
        try:
            # Log the label parameter to check for leading spaces
            logger.debug(
                f"get_knowledge_graph called with label: '{label}' (length: {len(label)}, repr: {repr(label)})"
            )

            return await rag.get_knowledge_graph(
                node_label=label,
                max_depth=max_depth,
                max_nodes=max_nodes,
            )
        except Exception as e:
            logger.error(f"Error getting knowledge graph for label '{label}': {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.get("/graph/papers/search", dependencies=[Depends(combined_auth)])
    async def search_papers(
        response: Response,
        q: Optional[str] = Query(
            None,
            description="DOI, Zotero key, BibTeX key, or words of the title, authors or year",
        ),
        keys: Optional[str] = Query(
            None,
            description=f"Comma-separated Zotero storage keys (at most {zotero_papers.MAX_SEARCH_KEYS}): only the papers carrying one of them",
        ),
        limit: Optional[int] = Query(
            None,
            description="Maximum papers to return (default 20, with keys their number)",
            ge=1,
            le=100,
        ),
    ):
        """Papers in the knowledge base matching ``q`` (fork; the WebUI's paper filter).

        Each result carries the paper id to pass to ``/graphs/paper`` (its DOI,
        else its Zotero key), a short citation, and how many of its references
        are library papers and in the knowledge base, and its ``tldr`` (null
        while the paper structure is off, or when it has none). Words match with
        typography folded on both sides; ``keys`` looks up several storage keys
        in one request, and ``q`` may then be left out. Every answer carries
        ``X-Paper-Search: 2``.
        """
        response.headers.update(_PAPER_SEARCH_HEADERS)
        key_list = None
        if keys is not None:
            key_list = [k.strip().upper() for k in keys.split(",") if k.strip()]
            if len(key_list) > zotero_papers.MAX_SEARCH_KEYS:
                raise _marked(
                    HTTPException(
                        status_code=422,
                        detail=f"keys takes at most {zotero_papers.MAX_SEARCH_KEYS} storage keys",
                    )
                )
        if q is None and not key_list:
            raise _marked(
                HTTPException(status_code=422, detail="q or keys is required")
            )
        if limit is None:
            limit = len(key_list) if key_list else 20
        try:
            found = await zotero_papers.search_papers(
                rag, q or "", limit, keys=key_list
            )
            tldrs = await zotero_struct.paper_tldrs(rag, [p["paper"] for p in found])
            for p in found:
                p["tldr"] = tldrs.get(p["paper"])
            return found
        except Exception as e:
            logger.error(f"Error searching papers with query '{q}': {str(e)}")
            logger.error(traceback.format_exc())
            raise _marked(internal_server_error(e))

    @router.post("/graph/papers/passages", dependencies=[Depends(combined_auth)])
    async def get_paper_passages(request: PaperPassagesRequest, response: Response):
        """The passages of one paper that best answer a question (fork).

        ``keys`` name the copies of one work. Its chunks -- all of them for a
        short work, else the best by vector similarity and by full-text rank,
        both kept to the work -- are reranked against the bare ``question``;
        the first chunk competes like any other. Returns ``keys`` (those in
        the knowledge base), ``n_chunks`` (the work's chunks) and ``passages``
        (best first, at most ``top_n``). Carries ``X-Paper-Search: 2``.
        """
        response.headers.update(_PAPER_SEARCH_HEADERS)
        try:
            return await zotero_papers.paper_passages(
                rag, request.keys, request.question, request.top_n
            )
        except Exception as e:
            logger.error(f"Error finding passages of {request.keys}: {str(e)}")
            logger.error(traceback.format_exc())
            raise _marked(internal_server_error(e))

    @router.post("/graph/sources/labels", dependencies=[Depends(combined_auth)])
    async def get_source_labels(request: SourceLabelsRequest):
        """Bibliographic labels for corpus file paths (fork; the WebUI's source display).

        Each result carries ``file_path``, ``authors``, ``title``, ``year``,
        ``short_authors`` ("A", "A & B", "A et al."), ``doi`` and ``label``
        ("Short authors Year · Title · DOI"); all but ``file_path`` are null
        for a path with no Zotero entry, so the client keeps showing the
        filename.
        """
        return {
            "labels": [zotero_citations.source_label(p) for p in request.file_paths]
        }

    @router.get("/graphs/paper", dependencies=[Depends(combined_auth)])
    async def get_paper_graph(
        paper: list[str] = Query(
            ...,
            description="DOI or Zotero storage key of a paper; repeat for several papers",
        ),
        mode: Literal["paper", "shared", "common"] = Query(
            "paper",
            description="paper: what the papers contributed; shared: only what each shares with the library papers it cites; common: only what at least two of them contributed",
        ),
        context: Literal["own", "kb", "linked"] = Query(
            "own",
            description="own: only the papers' own relations; kb: also every other relation between the shown entities; linked: also entities that link several shown ones",
        ),
        max_nodes: int = Query(1000, description="Maximum nodes to return", ge=1),
    ):
        """The knowledge graph of a few papers, of what each shares with its references, or of what they share (fork).

        Returns the ``/graphs`` structure plus ``paper``, a summary of the
        papers and their references; ``paper.reason`` says why a graph is empty.
        """
        try:
            return await zotero_papers.paper_graph(
                rag, paper, mode, min(max_nodes, rag.max_graph_nodes), context
            )
        except Exception as e:
            logger.error(f"Error getting paper graph for '{paper}': {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    # Fork: the library's citation structure (lightrag/zotero_struct.py). Every
    # route answers 501 while ZOTERO_STRUCT_SCHEMA is unset, the doc-status
    # storage is not PostgreSQL, or the schema is missing.
    async def _struct_call(what: str, call):
        try:
            return await call
        except zotero_struct.Unavailable as e:
            raise _struct_unavailable(e)
        except Exception as e:
            logger.error(f"Error {what}: {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.get("/graph/papers/related", dependencies=[Depends(combined_auth)])
    async def get_related_papers(
        paper: str = Query(
            ...,
            min_length=1,
            max_length=300,
            description="Zotero attachment key, DOI or structure paper id",
        ),
        relations: Optional[str] = Query(
            None,
            description="Comma-separated subset of cites, cited_by, coupled, coauthor (default: all)",
        ),
        limit: int = Query(20, ge=1, le=zotero_struct.MAX_LIMIT),
    ):
        """Papers linked to one paper by citation (either way), coupling or a shared author (fork).

        Returns ``paper``, ``totals`` per relation, ``ranking`` (how the
        score is made) and ``related`` (best first: ``reasons``,
        ``score``, coupling ``shared_refs`` / ``coupling_score``,
        ``shared_authors``, ``in_kb`` and ``key`` for the passages route);
        ``reason: "not_in_structure"`` when the paper is unknown.
        """
        wanted = None
        if relations is not None:
            wanted = [r.strip() for r in relations.split(",") if r.strip()]
            unknown = [r for r in wanted if r not in zotero_struct.RELATIONS]
            if unknown or not wanted:
                raise HTTPException(
                    status_code=422,
                    detail="relations takes "
                    + ", ".join(zotero_struct.RELATIONS)
                    + (f"; unknown: {', '.join(unknown)}" if unknown else ""),
                )
        return await _struct_call(
            f"finding papers related to '{paper}'",
            zotero_struct.related_papers(rag, paper, wanted, limit),
        )

    @router.get("/graph/papers/topics", dependencies=[Depends(combined_auth)])
    async def get_paper_topics(
        q: Optional[str] = Query(
            None, max_length=200, description="Words of the topic name"
        ),
        level: Optional[Literal["domain", "field", "subfield", "topic"]] = Query(None),
        limit: int = Query(20, ge=1, le=zotero_struct.MAX_LIMIT),
    ):
        """Topics with a name word for every word of ``q``, at any level or one (fork).

        A word matches a whole word of the name, or the start of one when it has
        at least 4 letters.

        Each carries ``topic_id``, ``name``, ``level``, ``path`` (domain to
        topic), ``n_papers`` (papers with a topic under it) and ``n_primary``
        (papers whose primary topic is under it); ``total`` counts them all.
        """
        return await _struct_call(
            f"listing topics for '{q}'",
            zotero_struct.list_topics(rag, q or "", level, limit),
        )

    @router.get("/graph/papers/by_topic", dependencies=[Depends(combined_auth)])
    async def get_papers_by_topic(
        topic: str = Query(
            ...,
            min_length=1,
            max_length=200,
            description="Topic id at any level (topic:, subfield:, field:, domain:) or words of its name",
        ),
        limit: int = Query(20, ge=1, le=zotero_struct.MAX_LIMIT),
        primary_only: bool = Query(
            False, description="Only papers whose primary topic is under the topic"
        ),
    ):
        """The papers under one topic, ranked (fork).

        Returns ``topic``, ``alternatives`` (other name matches), ``total``,
        ``in_kb``, ``ranking`` and ``papers``; ``reason: "no_topic"`` when
        nothing matches.
        """
        return await _struct_call(
            f"listing papers of topic '{topic}'",
            zotero_struct.papers_by_topic(rag, topic, limit, primary_only),
        )

    @router.get("/graph/papers/connect", dependencies=[Depends(combined_auth)])
    async def get_paper_connection(
        a: str = Query(..., min_length=1, max_length=300),
        b: str = Query(..., min_length=1, max_length=300),
        paths: int = Query(3, ge=1, le=zotero_struct.MAX_PATHS),
        max_hops: int = Query(6, ge=1, le=zotero_struct.MAX_HOPS),
    ):
        """What connects two papers: paths over citations and coupling, and direct links (fork).

        Returns ``a``, ``b``, ``links`` (citation, coupling, shared authors,
        same topic / subfield / field, papers citing both, library papers
        both cite) and ``paths`` (cheapest first, hub papers penalised, each
        step labelled with its relation; at most ``max_hops`` steps, and
        ``reason: not_connected`` says so when there is none). Shared entities are not part of
        it: ``/graphs/paper?mode=common`` shows them.
        """
        return await _struct_call(
            f"connecting '{a}' and '{b}'",
            zotero_struct.connect_papers(rag, a, b, paths, max_hops),
        )

    @router.get("/graph/papers/citation", dependencies=[Depends(combined_auth)])
    async def get_paper_citation(
        citing: str = Query(..., min_length=1, max_length=300),
        cited: str = Query(..., min_length=1, max_length=300),
    ):
        """How one library paper cites another: the citing sentences, their intents and whether the citation is influential (fork).

        Returns ``citing`` and ``cited`` (paper summaries), ``edge`` (``source``,
        ``is_influential``, ``intents``, ``n_contexts``) and ``contexts`` (at
        most 20: ``ordinal``, ``text``, ``intents``). ``reason``:
        ``no_citation`` (the library has no such edge; ``cited_cites_citing``
        says whether it runs the other way), ``not_in_structure`` (with
        ``missing``), ``no_contexts_table`` (the edge facts are still returned).
        """
        return await _struct_call(
            f"getting the citation of '{cited}' by '{citing}'",
            zotero_struct.citation_context(rag, citing, cited),
        )

    @router.get("/graph/papers/similar", dependencies=[Depends(combined_auth)])
    async def get_similar_papers(
        paper: str = Query(..., min_length=1, max_length=300),
        limit: int = Query(10, ge=1, le=zotero_struct.MAX_SIMILAR),
        in_kb: bool = Query(
            False, description="Only papers with text in the knowledge base"
        ),
    ):
        """The papers with the nearest SPECTER2 embeddings, cited or not (fork).

        Returns ``paper`` and ``similar`` (best first: ``similarity``, cosine,
        and ``links``, how the library relates the paper to it: ``cites``,
        ``cited_by``, ``coupled``, ``coauthor``; empty when unlinked).
        ``reason``: ``not_in_structure``, ``no_embeddings`` (no such table),
        ``no_embedding`` (this paper has none).
        """
        return await _struct_call(
            f"finding papers similar to '{paper}'",
            zotero_struct.similar_papers(rag, paper, limit, in_kb),
        )

    @router.get("/graph/papers/outside", dependencies=[Depends(combined_auth)])
    async def get_outside_works(
        paper: str = Query(..., min_length=1, max_length=300),
        limit: int = Query(20, ge=1, le=zotero_struct.MAX_LIMIT),
    ):
        """The outside works that one paper cites and at least 2 library papers cite, ranked by how many cite them (fork).

        Only works cited by 2 or more library papers are stored, so a work that
        only this paper cites is not listed. Returns ``paper``, ``total``, ``ranking`` and ``works`` (each with
        ``doi``, ``title``, ``year``, ``first_author``, ``venue``,
        ``n_library_citers`` and ``also_cited_by``: up to 5 other library
        papers citing it). ``reason``: ``not_in_structure``,
        ``no_external_works``.
        """
        return await _struct_call(
            f"listing the outside works cited by '{paper}'",
            zotero_struct.outside_works(rag, paper, limit),
        )

    @router.get("/graph/papers/missing", dependencies=[Depends(combined_auth)])
    async def get_missing_works(
        limit: int = Query(50, ge=1, le=zotero_struct.MAX_LIMIT),
        topic: Optional[str] = Query(
            None,
            max_length=200,
            description="Count only citers under this topic (id at any level or words of its name)",
        ),
        min_citers: int = Query(
            2,
            ge=1,
            description="At least this many citers (library-wide, or under the topic); only works with 2 or more library citers are stored",
        ),
    ):
        """What the library cites but does not hold: outside works cited by many library papers (fork).

        Returns ``total``, ``ranking`` and ``works`` as ``/graph/papers/outside``;
        with ``topic`` only citers under it count and each work carries
        ``n_citers_in_topic``. ``reason``: ``no_topic``, ``no_external_works``.
        """
        return await _struct_call(
            "listing the works the library cites but does not hold",
            zotero_struct.missing_works(rag, topic or "", limit, min_citers),
        )

    # Fork: a paper's PDF from the library's Zotero storage, and what can be done
    # about a paper that is not in the knowledge base (lightrag/zotero_files.py).
    @router.get("/graph/papers/file", dependencies=[Depends(combined_auth)])
    async def get_paper_file(
        paper: str = Query(
            "", max_length=300, description="DOI, attachment key or parent item key"
        ),
        key: list[str] = Query(
            [],
            max_length=zotero_files.MAX_KEYS,
            description="Zotero attachment keys; repeat",
        ),
    ):
        """The PDF of a paper from the library's Zotero storage (fork), shown inline.

        The attachment keys are ``key`` and those ``paper`` stands for; a copy
        in the knowledge base is preferred. Carries ``X-Paper-Key``, the key
        served. 404 ``no_pdf`` when none has a PDF, 501 while neither
        ``ZOTERO_STORAGE`` nor ``ZOTERO_SQLITE`` is set, 400 without ``paper``
        or ``key``.
        """
        if zotero_files.storage_dir() is None:
            raise HTTPException(
                status_code=501, detail="Paper files are not configured"
            )
        if not paper.strip() and not key:
            raise HTTPException(status_code=400, detail="paper or key is required")
        keys = zotero_files.resolve_keys(paper, key)
        found = zotero_files.pick_pdf(keys, await zotero_files.kb_keys(rag))
        if found is None:
            raise HTTPException(status_code=404, detail="no_pdf")
        served, path = found
        return FileResponse(
            path,
            media_type="application/pdf",
            filename=path.name,
            content_disposition_type="inline",
            headers={"X-Paper-Key": served},
        )

    @router.get("/graph/papers/kb_status", dependencies=[Depends(combined_auth)])
    async def get_paper_kb_status(
        paper: str = Query(
            "", max_length=300, description="DOI, attachment key or parent item key"
        ),
        key: list[str] = Query(
            [],
            max_length=zotero_files.MAX_KEYS,
            description="Zotero attachment keys; repeat",
        ),
    ):
        """Where a paper stands relative to the knowledge base (fork).

        Returns ``keys`` (its attachment keys), ``doi``, ``state``,
        ``held_keys``, ``pdf`` (Zotero holds a PDF), ``can_queue`` and
        ``upload`` (the upload switch is on). ``state``, first match wins:
        ``in_kb``, ``ingesting``, ``queued``, ``held`` (a converted document
        waits for release), ``failed``, ``pdf_not_held``, ``no_pdf``.
        """
        return await zotero_files.kb_status(rag, paper, key)

    @router.post("/graph/papers/ingest_next", dependencies=[Depends(combined_auth)])
    async def ingest_paper_next(request: IngestNextRequest):
        """Release a held paper ahead of the next wave (fork).

        Queues the paper's held keys in the release-first file. 501 while the
        hold directory or that file is not configured; 409 with the paper's
        ``state`` as the detail when no key is held.
        """
        if zotero_files.hold_dir() is None or zotero_files.release_first_file() is None:
            raise HTTPException(status_code=501, detail="Ingest-next is not configured")
        keys = zotero_files.resolve_keys(request.paper, request.keys)
        held = zotero_files.held_keys(keys)
        if not held:
            status = await zotero_files.kb_status(rag, request.paper, request.keys)
            raise HTTPException(status_code=409, detail=status["state"])
        try:
            queued, already = zotero_files.queue_keys(held)
        except OSError as e:
            logger.error(f"Error queueing {held}: {e}")
            raise internal_server_error(e)
        return {"queued": queued, "already": already, "state": "queued"}

    @router.get("/graphs/paper/map", dependencies=[Depends(combined_auth)])
    async def get_paper_map(
        paper: list[str] = Query(
            ...,
            description="Zotero attachment key or DOI of a paper; repeat for several papers",
        ),
        hops: int = Query(1, ge=1, le=2),
        max_nodes: int = Query(
            zotero_struct.MAP_DEFAULT_NODES,
            description="Maximum papers to return (the server's own node limit is the ceiling)",
            ge=1,
        ),
    ):
        """A graph of papers around a few papers: citations and coupling, one or two hops (fork).

        Returns the ``/graphs`` structure (papers as nodes, ``entity_type``
        the field of their primary topic) plus ``paper``, the chosen papers'
        summaries and the view's counts; ``paper.reason`` says why a graph
        is empty or has no edges. At most ``max_nodes`` papers (default 150,
        never more than the server's node limit): the chosen ones, then the
        strongest neighbours; ``is_truncated`` is true only when papers were left
        out (``paper.n_papers`` found, ``paper.shown_papers`` shown,
        ``paper.max_nodes`` the limit applied, ``paper.max_nodes_cap`` the
        ceiling). Links are thinned: all of a chosen paper's, the strongest few
        of every other paper, at most 4 x the paper limit in all, and every
        shown paper keeps its strongest link (``paper.n_links`` found,
        ``paper.shown_links`` drawn, ``paper.links_thinned``).
        """
        if any(len(p) > 300 for p in paper):
            raise HTTPException(status_code=422, detail="a paper id is too long")
        # The JSON is made in the worker thread that builds the map, so the
        # event loop never serialises a large graph.
        body = await _struct_call(
            f"getting the paper map for '{paper}'",
            zotero_struct.paper_map(rag, paper, hops, max_nodes, encode=True),
        )
        return Response(content=body, media_type="application/json")

    @router.get("/graph/entity/exists", dependencies=[Depends(combined_auth)])
    async def check_entity_exists(
        name: str = Query(..., description="Entity name to check"),
    ):
        """
        Check if an entity with the given name exists in the knowledge graph

        Args:
            name (str): Name of the entity to check

        Returns:
            Dict[str, bool]: Dictionary with 'exists' key indicating if entity exists
        """
        try:
            # Same resolution as the write paths, so a name POST /graph/entity/create
            # accepted reports as existing.
            resolved = await resolve_entity_name_for_lookup(
                rag.chunk_entity_relation_graph, name
            )
            exists = await rag.chunk_entity_relation_graph.has_node(resolved)
            return {"exists": exists}
        except Exception as e:
            logger.error(f"Error checking entity existence for '{name}': {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.post("/graph/entity/edit", dependencies=[Depends(combined_auth)])
    async def update_entity(request: EntityUpdateRequest):
        """
        Update an entity's properties in the knowledge graph

        This endpoint allows updating entity properties, including renaming entities.
        When renaming to an existing entity name, the behavior depends on allow_merge:

        Args:
            request (EntityUpdateRequest): Request containing:
                - entity_name (str): Name of the entity to update
                - updated_data (Dict[str, Any]): Properties to update. Only
                  entity_name (rename target), entity_type, description,
                  source_id and file_path are accepted, each as a string; any
                  other key or a non-string value is rejected with 400.
                - allow_rename (bool): Whether to allow entity renaming (default: False)
                - allow_merge (bool): Whether to merge into existing entity when renaming
                                     causes name conflict (default: False)

        Returns:
            Dict with the following structure:
            {
                "status": "success",
                "message": "Entity updated successfully" | "Entity merged successfully into 'target_name'",
                "data": {
                    "entity_name": str,        # Final entity name
                    "description": str,        # Entity description
                    "entity_type": str,        # Entity type
                    "source_id": str,         # Source chunk IDs
                    ...                       # Other entity properties
                },
                "operation_summary": {
                    "merged": bool,           # Whether entity was merged into another
                    "merge_status": str,      # "success" | "failed" | "not_attempted"
                    "merge_error": str | None, # Error message if merge failed
                    "operation_status": str,  # "success" | "partial_success" | "failure"
                    "target_entity": str | None, # Target entity name if renaming/merging
                    "final_entity": str,      # Final entity name after operation
                    "renamed": bool           # Whether entity was renamed
                }
            }

        operation_status values explained:
            - "success": All operations completed successfully
                * For simple updates: entity properties updated
                * For renames: entity renamed successfully
                * For merges: non-name updates applied AND merge completed

            - "partial_success": Update succeeded but merge failed
                * Non-name property updates were applied successfully
                * Merge operation failed (entity not merged)
                * Original entity still exists with updated properties
                * Use merge_error for failure details

            - "failure": Operation failed completely
                * If merge_status == "failed": Merge attempted but both update and merge failed
                * If merge_status == "not_attempted": Regular update failed
                * No changes were applied to the entity

        merge_status values explained:
            - "success": Entity successfully merged into target entity
            - "failed": Merge operation was attempted but failed
            - "not_attempted": No merge was attempted (normal update/rename)

        Behavior when renaming to an existing entity:
            - If allow_merge=False: Raises ValueError with 400 status (default behavior)
            - If allow_merge=True: Automatically merges the source entity into the existing target entity,
                                  preserving all relationships and applying non-name updates first

        Example Request (simple update):
            POST /graph/entity/edit
            {
                "entity_name": "Tesla",
                "updated_data": {"description": "Updated description"},
                "allow_rename": false,
                "allow_merge": false
            }

        Example Response (simple update success):
            {
                "status": "success",
                "message": "Entity updated successfully",
                "data": { ... },
                "operation_summary": {
                    "merged": false,
                    "merge_status": "not_attempted",
                    "merge_error": null,
                    "operation_status": "success",
                    "target_entity": null,
                    "final_entity": "Tesla",
                    "renamed": false
                }
            }

        Example Request (rename with auto-merge):
            POST /graph/entity/edit
            {
                "entity_name": "Elon Msk",
                "updated_data": {
                    "entity_name": "Elon Musk",
                    "description": "Corrected description"
                },
                "allow_rename": true,
                "allow_merge": true
            }

        Example Response (merge success):
            {
                "status": "success",
                "message": "Entity merged successfully into 'Elon Musk'",
                "data": { ... },
                "operation_summary": {
                    "merged": true,
                    "merge_status": "success",
                    "merge_error": null,
                    "operation_status": "success",
                    "target_entity": "Elon Musk",
                    "final_entity": "Elon Musk",
                    "renamed": true
                }
            }

        Example Response (partial success - update succeeded but merge failed):
            {
                "status": "success",
                "message": "Entity updated successfully",
                "data": { ... },  # Data reflects updated "Elon Msk" entity
                "operation_summary": {
                    "merged": false,
                    "merge_status": "failed",
                    "merge_error": "Target entity locked by another operation",
                    "operation_status": "partial_success",
                    "target_entity": "Elon Musk",
                    "final_entity": "Elon Msk",  # Original entity still exists
                    "renamed": true
                }
            }
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            result = await rag.aedit_entity(
                entity_name=request.entity_name,
                updated_data=request.updated_data,
                allow_rename=request.allow_rename,
                allow_merge=request.allow_merge,
            )

            # Extract operation_summary from result, with fallback for backward compatibility
            operation_summary = result.get(
                "operation_summary",
                {
                    "merged": False,
                    "merge_status": "not_attempted",
                    "merge_error": None,
                    "operation_status": "success",
                    "target_entity": None,
                    "final_entity": request.updated_data.get(
                        "entity_name", request.entity_name
                    ),
                    "renamed": request.updated_data.get(
                        "entity_name", request.entity_name
                    )
                    != request.entity_name,
                },
            )

            # Separate entity data from operation_summary for clean response
            entity_data = dict(result)
            entity_data.pop("operation_summary", None)

            # Generate appropriate response message based on merge status
            response_message = (
                f"Entity merged successfully into '{operation_summary['final_entity']}'"
                if operation_summary.get("merged")
                else "Entity updated successfully"
            )
            return {
                "status": "success",
                "message": response_message,
                "data": entity_data,
                "operation_summary": operation_summary,
            }
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded, f"updating entity '{request.entity_name}'"
            )
        except ValueError as ve:
            logger.error(
                f"Validation error updating entity '{request.entity_name}': {str(ve)}"
            )
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(f"Error updating entity '{request.entity_name}': {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.post("/graph/relation/edit", dependencies=[Depends(combined_auth)])
    async def update_relation(request: RelationUpdateRequest):
        """Update a relation's properties in the knowledge graph

        Args:
            request (RelationUpdateRequest): Request containing source ID,
                target ID and updated data. Only description, keywords,
                source_id and file_path (strings) and weight (number) are
                accepted in updated_data; any other key or a value of the wrong
                shape is rejected with 400. The complete updated relation must
                keep weight at or above its distinct-source evidence count;
                set source_id to an empty string in the same edit before
                assigning a smaller fractional weight.

        Returns:
            Dict: Updated relation information
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            result = await rag.aedit_relation(
                source_entity=request.source_id,
                target_entity=request.target_id,
                updated_data=request.updated_data,
            )
            return {
                "status": "success",
                "message": "Relation updated successfully",
                "data": result,
            }
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded,
                (
                    f"updating relation between '{request.source_id}' and "
                    f"'{request.target_id}'"
                ),
            )
        except ValueError as ve:
            logger.error(
                f"Validation error updating relation between '{request.source_id}' and '{request.target_id}': {str(ve)}"
            )
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(
                f"Error updating relation between '{request.source_id}' and '{request.target_id}': {str(e)}"
            )
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.post("/graph/entity/create", dependencies=[Depends(combined_auth)])
    async def create_entity(request: EntityCreateRequest):
        """
        Create a new entity in the knowledge graph

        This endpoint creates a new entity node in the knowledge graph with the specified
        properties. The system automatically generates vector embeddings for the entity
        to enable semantic search and retrieval.

        Request Body:
            entity_name (str): Unique name identifier for the entity
            entity_data (dict): Entity properties including:
                - description (str): Textual description of the entity
                - entity_type (str): Category/type of the entity (e.g., PERSON, ORGANIZATION, LOCATION)
                - source_id (str): Related chunk_id from which the description originates
                - Additional custom properties as needed

        Response Schema:
            {
                "status": "success",
                "message": "Entity 'Tesla' created successfully",
                "data": {
                    "entity_name": "Tesla",
                    "description": "Electric vehicle manufacturer",
                    "entity_type": "ORGANIZATION",
                    "source_id": "chunk-123<SEP>chunk-456"
                    ... (other entity properties)
                }
            }

        HTTP Status Codes:
            200: Entity created successfully
            400: Invalid request (e.g., missing required fields, duplicate entity)
            500: Internal server error

        Example Request:
            POST /graph/entity/create
            {
                "entity_name": "Tesla",
                "entity_data": {
                    "description": "Electric vehicle manufacturer",
                    "entity_type": "ORGANIZATION"
                }
            }
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            # Use the proper acreate_entity method which handles:
            # - Graph lock for concurrency
            # - Vector embedding creation in entities_vdb
            # - Metadata population and defaults
            # - Index consistency via _edit_entity_done
            result = await rag.acreate_entity(
                entity_name=request.entity_name,
                entity_data=request.entity_data,
            )
            created_entity_name = result.get("entity_name", request.entity_name)

            return {
                "status": "success",
                "message": f"Entity '{created_entity_name}' created successfully",
                "data": result,
            }
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded, f"creating entity '{request.entity_name}'"
            )
        except ValueError as ve:
            logger.error(
                f"Validation error creating entity '{request.entity_name}': {str(ve)}"
            )
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(f"Error creating entity '{request.entity_name}': {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.post("/graph/relation/create", dependencies=[Depends(combined_auth)])
    async def create_relation(request: RelationCreateRequest):
        """
        Create a new relationship between two entities in the knowledge graph

        This endpoint establishes an undirected relationship between two existing entities.
        The provided source/target order is accepted for convenience, but the backend
        stored edge is undirected and may be returned with the entities swapped.
        Both entities must already exist in the knowledge graph. The system automatically
        generates vector embeddings for the relationship to enable semantic search and graph traversal.

        Prerequisites:
            - Both source_entity and target_entity must exist in the knowledge graph
            - Use /graph/entity/create to create entities first if they don't exist

        Request Body:
            source_entity (str): Name of the source entity (relationship origin)
            target_entity (str): Name of the target entity (relationship destination)
            relation_data (dict): Relationship properties including:
                - description (str): Textual description of the relationship
                - keywords (str): Comma-separated keywords describing the relationship type
                - source_id (str): Distinct evidence chunk IDs separated by <SEP>;
                  omit for a source-less relation
                - weight (float): Evidence-count floor plus an optional importance
                  boost (default: 1.0); must be non-negative and no smaller than
                  the number of distinct real source IDs
                - Additional custom properties as needed

        Response Schema:
            {
                "status": "success",
                "message": "Relation created successfully between 'Elon Musk' and 'Tesla'",
                "data": {
                    "src_id": "Elon Musk",
                    "tgt_id": "Tesla",
                    "description": "Elon Musk is the CEO of Tesla",
                    "keywords": "CEO, founder",
                    "source_id": "chunk-123<SEP>chunk-456",
                    "weight": 2.0,
                    ... (other relationship properties)
                }
            }

        HTTP Status Codes:
            200: Relationship created successfully
            400: Invalid request (e.g., missing entities, invalid data, duplicate relationship)
            500: Internal server error

        Example Request:
            POST /graph/relation/create
            {
                "source_entity": "Elon Musk",
                "target_entity": "Tesla",
                "relation_data": {
                    "description": "Elon Musk is the CEO of Tesla",
                    "keywords": "CEO, founder",
                    "source_id": "chunk-123",
                    "weight": 1.0
                }
            }
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            # Use the proper acreate_relation method which handles:
            # - Graph lock for concurrency
            # - Entity existence validation
            # - Duplicate relation checks
            # - Vector embedding creation in relationships_vdb
            # - Index consistency via _edit_relation_done
            result = await rag.acreate_relation(
                source_entity=request.source_entity,
                target_entity=request.target_entity,
                relation_data=request.relation_data,
            )

            return {
                "status": "success",
                "message": f"Relation created successfully between '{request.source_entity}' and '{request.target_entity}'",
                "data": result,
            }
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded,
                (
                    f"creating relation between '{request.source_entity}' and "
                    f"'{request.target_entity}'"
                ),
            )
        except ValueError as ve:
            logger.error(
                f"Validation error creating relation between '{request.source_entity}' and '{request.target_entity}': {str(ve)}"
            )
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(
                f"Error creating relation between '{request.source_entity}' and '{request.target_entity}': {str(e)}"
            )
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.post("/graph/entities/merge", dependencies=[Depends(combined_auth)])
    async def merge_entities(request: EntityMergeRequest):
        """
        Merge multiple entities into a single entity, preserving all relationships

        This endpoint consolidates duplicate or misspelled entities while preserving the entire
        graph structure. It's particularly useful for cleaning up knowledge graphs after document
        processing or correcting entity name variations.

        What the Merge Operation Does:
            1. Deletes the specified source entities from the knowledge graph
            2. Transfers all relationships from source entities to the target entity
            3. Intelligently merges duplicate relationships (if multiple sources have the same relationship)
            4. Updates vector embeddings for accurate retrieval and search
            5. Preserves the complete graph structure and connectivity
            6. Maintains relationship properties and metadata

        Use Cases:
            - Fixing spelling errors in entity names (e.g., "Elon Msk" -> "Elon Musk")
            - Consolidating duplicate entities discovered after document processing
            - Merging name variations (e.g., "NY", "New York", "New York City")
            - Cleaning up the knowledge graph for better query performance
            - Standardizing entity names across the knowledge base

        Request Body:
            entities_to_change (list[str]): List of entity names to be merged and deleted
            entity_to_change_into (str): Target entity that will receive all relationships

        Response Schema:
            {
                "status": "success",
                "message": "Successfully merged 2 entities into 'Elon Musk'",
                "data": {
                    "merged_entity": "Elon Musk",
                    "deleted_entities": ["Elon Msk", "Ellon Musk"],
                    "relationships_transferred": 15,
                    ... (merge operation details)
                }
            }

        HTTP Status Codes:
            200: Entities merged successfully
            400: Invalid request (e.g., empty entity list, source entity doesn't exist,
                 or a name is empty after normalization)
            500: Internal server error

        Example Request:
            POST /graph/entities/merge
            {
                "entities_to_change": ["Elon Msk", "Ellon Musk"],
                "entity_to_change_into": "Elon Musk"
            }

        Note:
            - The target entity may already exist or may be a new canonical name
            - Source entities will be permanently deleted after the merge
            - This operation cannot be undone, so verify entity names before merging
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            result = await rag.amerge_entities(
                source_entities=request.entities_to_change,
                target_entity=request.entity_to_change_into,
            )
            merged_entity_name = result.get(
                "entity_name", request.entity_to_change_into
            )
            return {
                "status": "success",
                "message": f"Successfully merged {len(request.entities_to_change)} entities into '{merged_entity_name}'",
                "data": result,
            }
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded,
                (
                    f"merging entities {request.entities_to_change} into "
                    f"'{request.entity_to_change_into}'"
                ),
            )
        except ValueError as ve:
            logger.error(
                f"Validation error merging entities {request.entities_to_change} into '{request.entity_to_change_into}': {str(ve)}"
            )
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(
                f"Error merging entities {request.entities_to_change} into '{request.entity_to_change_into}': {str(e)}"
            )
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.delete(
        "/graph/entity/delete",
        response_model=DeletionResult,
        dependencies=[Depends(combined_auth)],
    )
    async def delete_entity(request: DeleteEntityRequest):
        """
        Delete an entity and all its relationships from the knowledge graph.

        Args:
            request (DeleteEntityRequest): The request body containing the entity name.

        Returns:
            DeletionResult: An object containing the outcome of the deletion process.

        Raises:
            HTTPException: If the entity is not found (404), an entity name
                cannot address any entity (400), or an error occurs (500).
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            result = await rag.adelete_by_entity(entity_name=request.entity_name)
            if result.status == "not_found":
                raise HTTPException(status_code=404, detail=result.message)
            if result.status == "fail":
                raise HTTPException(
                    status_code=_failed_deletion_status(result), detail=result.message
                )
            # Set doc_id to empty string since this is an entity operation, not document
            result.doc_id = ""
            return result
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded, f"deleting entity '{request.entity_name}'"
            )
        except Exception as e:
            error_msg = f"Error deleting entity '{request.entity_name}': {str(e)}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.delete(
        "/graph/relation/delete",
        response_model=DeletionResult,
        dependencies=[Depends(combined_auth)],
    )
    async def delete_relation(request: DeleteRelationRequest):
        """
        Delete a relationship between two entities from the knowledge graph.

        Args:
            request (DeleteRelationRequest): The request body containing the source and target entity names.

        Returns:
            DeletionResult: An object containing the outcome of the deletion process.

        Raises:
            HTTPException: If the relation is not found (404), an entity name
                cannot address any entity (400), or an error occurs (500).
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            result = await rag.adelete_by_relation(
                source_entity=request.source_entity,
                target_entity=request.target_entity,
            )
            if result.status == "not_found":
                raise HTTPException(status_code=404, detail=result.message)
            if result.status == "fail":
                raise HTTPException(
                    status_code=_failed_deletion_status(result), detail=result.message
                )
            # Set doc_id to empty string since this is a relation operation, not document
            result.doc_id = ""
            return result
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded,
                (
                    f"deleting relation from '{request.source_entity}' to "
                    f"'{request.target_entity}'"
                ),
            )
        except Exception as e:
            error_msg = f"Error deleting relation from '{request.source_entity}' to '{request.target_entity}': {str(e)}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    return router
