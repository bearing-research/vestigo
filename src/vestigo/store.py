"""Artifact store: immutable versioned artifacts plus mutable name, alias and tag pointers.

Metadata lives in SQLite (or Postgres via a dialect); bytes live in a pluggable
``BlobStore`` as ``{id}@v={version}.arrow`` Arrow IPC streams. Artifacts
deduplicate by provenance hash: at most one ready row per
``(tenant, provenance_hash)``.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import re
import secrets
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, NotRequired, TypedDict, cast

from vestigo import uris
from vestigo.build_store import OPEN_BUILD_INDEX_SQL
from vestigo.graph import (
    GRAPH_DDL,
    LINK_DDL,
    LINK_TARGET_INDEX,
    GraphStore,
    NodeId,
    NodeSpec,
    _checked_id,
    identity_scope,
)
from vestigo.provenance import TransformSpec, parse_transform_spec
from vestigo.releases import RELEASE_DDL
from vestigo.sql_backend import (
    SqlDialect,
    SqliteDialect,
    SqlValue,
    StoreConnection,
    StoreRow,
    one,
)
from vestigo.tables import LEDGER_TABLES, TRANSIENT_TABLES

if TYPE_CHECKING:
    from vestigo.blob_store import BlobStore

logger = logging.getLogger(__name__)


# --- Data types ---


class ArtifactNotFoundError(ValueError):
    """The artifact version does not exist, or belongs to a tenant the caller cannot write in.

    One error for both, so a write cannot tell another tenant's artifact from a missing one.
    """


class BlobNotVerified(RuntimeError):
    """A version's bytes, read with ``verify=True``, do not hash to its recorded digest.

    Also raised when the version records no digest to check against (a row from before
    the column), and for a version not ``ready`` or ``superseded``, whose bytes may still
    change: in each, nothing was checked.
    """


class ArtifactImportConflict(ValueError):
    """An artifact arriving from elsewhere claims an id another one holds.

    Ids are not globally unique: notebook output ids derive from notebook and cell
    ids, so two people editing one repository can produce the same id for
    different bytes. Keeping the existing row silently would point the newcomer's
    name, tags and descendants at someone else's bytes.
    """


class ArtifactImportInProgress(ArtifactImportConflict):
    """The ``id@v=N`` an import names is being built here; retry once it settles.

    The build may still succeed with its own bytes, or fail, after which the
    import fills the failed row in.
    """


class ArtifactIdTaken(ValueError):
    """Another tenant's versions hold this artifact id.

    A version appended under it would become that tenant's latest, which its
    notebook reads and retention protects.
    """


def _reject_unaddressable_id(artifact_id: str) -> None:
    """Refuse an id no ``id@v=N`` reference could name: empty, or holding ``@v=``.

    Lineage edges and URIs split ``id@v=N`` at its ``@v=``, so such an id would
    silently have no lineage. Any other ``@`` is the consumer's (``x@iter=3``).
    """
    if not artifact_id:
        raise ValueError("an artifact id is required")
    if "@v=" in artifact_id:
        raise ValueError(f"an artifact id cannot contain '@v=': {artifact_id!r}")


def reject_unsafe_artifact_id(artifact_id: str) -> None:
    """Refuse an id that would name a path or another id's blob, or that no reference can name.

    An id becomes a blob key, so a separator or ``..`` segment would write outside
    the blob store, and a ``~<attempt>`` ending is the key :func:`attempt_blob_id`
    gives another id's build attempt. :meth:`ArtifactStore.create_artifact` and every
    import check it.
    """
    _reject_unaddressable_id(artifact_id)
    if "/" in artifact_id or "\\" in artifact_id or ".." in Path(artifact_id).parts:
        raise ValueError(f"an artifact id cannot name a path: {artifact_id!r}")
    if _ATTEMPT_SUFFIX.search(artifact_id):
        raise ValueError(f"an artifact id cannot end in '~' and an attempt id: {artifact_id!r}")


_ATTEMPT_PATTERN = re.compile(r"[0-9a-f]{16,64}")
_ATTEMPT_SUFFIX = re.compile(r"~[0-9a-f]{16,64}\Z")


def attempt_blob_id(artifact_id: str, attempt: str) -> str:
    """The blob id one build attempt writes a version's bytes under.

    The attempt id comes from a signed upload URL and becomes part of a blob key,
    so it is held to lowercase hex.
    """
    if not _ATTEMPT_PATTERN.fullmatch(attempt):
        raise ValueError(f"not a build attempt id: {attempt!r}")
    return f"{artifact_id}~{attempt}"


# How long bytes uploaded ahead of an import wait for it. An import follows its
# upload within seconds; a day covers a caller retrying through an outage.
IMPORT_STAGING_TTL_SECONDS = 86_400.0


def staged_import_key(tenant: str | None, content_sha256: str, token: str) -> tuple[str, int]:
    """The blob key bytes uploaded ahead of an import wait under.

    Uses version 0, which no artifact can have, so a staged upload never collides
    with an artifact's key. Each staging's *token* gives it a key of its own, so ending
    one staging never takes another's bytes; a staging from before tokens (``""``) has
    the digest's shared key.
    """
    tenant_key = hashlib.sha256((tenant or "").encode()).hexdigest()[:16]
    suffix = f"-{token}" if token else ""
    return f"import-staging-{tenant_key}-{content_sha256}{suffix}", 0


class ImportStagingLost(RuntimeError):
    """A staging's upload outlasted ``IMPORT_STAGING_TTL_SECONDS``, and a drop took it."""


def _no_bytes_error(artifact_id: str, version: int) -> ValueError:
    return ValueError(
        f"Artifact {artifact_id}@v={version} has no bytes stored; write them before finalizing"
    )


class BuildLeaseLost(RuntimeError):
    """A build attempt tried to publish after its lease moved to another."""


# Completes a build inside finalize's transaction, given the artifact the
# build produced; False when the caller no longer holds the build's lease.
BuildFence = Callable[[StoreConnection, str, int], bool]


_VERSION_TEXT = re.compile(r"0|[1-9][0-9]*")


def _ancestor_of(input_uri: str, recorded: object) -> tuple[str, int] | None:
    """The ``(id, version)`` an input edge names, or None if it is not one.

    Edges are ``{input_uri: recorded_version}``: the uri may be an artifact or a
    name, the value is the version that answered. Retention (``_Holds.read_by``) and
    lineage (``ancestor_transform_specs``) both resolve edges here; a walk that resolved
    them otherwise would let the two disagree.
    """
    if not isinstance(recorded, str):
        return None
    if not (
        input_uri.startswith(uris.artifact_uri_prefix())
        or input_uri.startswith(uris.name_uri_prefix())
    ):
        return None
    artifact_id, separator, version = recorded.partition("@v=")
    # As the store writes a version: ``isdigit`` also takes "²", which ``int`` refuses,
    # other scripts' digits and leading zeros, each a second spelling of a version.
    if not separator or not _VERSION_TEXT.fullmatch(version):
        return None
    return artifact_id, int(version)


def _split_ref(ref: str) -> tuple[str, int]:
    """``id@v=N`` as the store writes it, split."""
    artifact_id, _, version = ref.partition("@v=")
    return artifact_id, int(version)


def _digest_of(blob: bytes | Path) -> str:
    """The sha256 of bytes in memory or in a local file, the file streamed."""
    if isinstance(blob, bytes):
        return hashlib.sha256(blob).hexdigest()
    from vestigo.blob_store import BLOB_STREAM_CHUNK_BYTES

    hasher = hashlib.sha256()
    with blob.open("rb") as source:
        while chunk := source.read(BLOB_STREAM_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def _own_blob_key(artifact_id: str, version: int, attempt: str | None) -> tuple[str, int]:
    """The blob key a version's own bytes are under: its build attempt's, else its id's."""
    return (attempt_blob_id(artifact_id, attempt) if attempt else artifact_id), version


def _key_ref(key: tuple[str, int]) -> str:
    """A blob key as ``blob_of`` records it."""
    return f"{key[0]}@v={key[1]}"


def _blob_key_sql(alias: str) -> str:
    """The ``_key_ref`` of the key a row's bytes are under: ``blob_of``, else its own."""
    return (
        f"COALESCE({alias}.blob_of, CASE WHEN {alias}.blob_attempt IS NULL THEN {alias}.id "
        f"ELSE {alias}.id || '~' || {alias}.blob_attempt END || '@v=' || {alias}.version)"
    )


def _unwritable_key_sql(alias: str) -> str:
    """Whether a row's bytes are under a key no build attempt writes: one it read, or
    its own plain key. The only keys another version may come to read."""
    return f"({alias}.blob_of IS NOT NULL OR {alias}.blob_attempt IS NULL)"


# A sweep batch holds it exclusively; a writer that can create a hold, shared
# (``ArtifactStore._hold_off_sweeps``).
# Advisory keys of the ledger's own, each holding "/", which no artifact id may: an id
# spelling one took the lock its writer already held, or the sweep's, and deadlocked.
_SWEEP_KEY = "vestigo/sweep"
_AUDIT_KEY = "vestigo/audit"
_SCHEMA_KEY = "vestigo/schema"

# What holds a version: each table of (artifact_id, version) rows, and the condition its
# rows hold under. The one list a sweep's selection reads (``_holds``) and its claim reads
# again (``_held_among``); publications hold revoked or not.
_HOLD_SOURCES = (
    ("artifact_publications", ""),
    ("retention_roots", ""),
    ("artifact_names", ""),
    ("artifact_aliases", ""),
    ("registry_pending", "action = 'set' AND artifact_id IS NOT NULL"),
)

# Keys per statement in a sweep's claim and delete: two parameters each, five times over in
# ``_held_among``, well under SQLite's 32766 and Postgres's 65535.
_KEY_CHUNK = 200


def _chunks[T](items: Sequence[T]) -> list[Sequence[T]]:
    return [items[start : start + _KEY_CHUNK] for start in range(0, len(items), _KEY_CHUNK)]


def _key_rows(keys: Sequence[tuple[str, int]]) -> tuple[str, list[SqlValue]]:
    """``VALUES (?, ?), ...`` for *keys*, to follow ``(id, version) IN``, and its parameters."""
    params: list[SqlValue] = []
    for artifact_id, version in keys:
        params.extend((artifact_id, version))
    return "VALUES " + ", ".join(["(?, ?)"] * len(keys)), params


def _deletion_order(
    chosen: Mapping[tuple[str, int], StoreRow],
    edges: Collection[tuple[tuple[str, int], tuple[str, int]]],
    reads: Collection[tuple[tuple[str, int], tuple[str, int]]] = (),
) -> list[list[StoreRow]]:
    """*chosen*'s rows in groups, each after every chosen row the sweep's claim needs
    gone first.

    A pointer before its canonical, a requirer before what it requires (*edges*, from
    requirer to required), an id's lower versions before its higher ones, and a reader
    before what it read (*reads*, from reader to input), so one that stays mid-sweep
    still finds its inputs to hold; a chain of any depth goes in one sweep. Ties go by
    requirement, pointer, version. Rows that need each other gone first (a version
    reading or requiring a lower one of its own id, a cycle of requirements through an
    id's versions) are one
    group, which the sweep takes whole or not at all: one at a time, a member that
    stayed could be left missing what another took, and a cycle of requirements could
    never go.
    """
    required = {to for _, to in edges}

    def rank(key: tuple[str, int]) -> tuple[bool, bool, int, str]:
        return (key in required, chosen[key]["superseded_by"] is None, key[1], key[0])

    after: dict[tuple[str, int], set[tuple[str, int]]] = {key: set() for key in chosen}

    def first(earlier: tuple[str, int], later: tuple[str, int]) -> None:
        if earlier != later and earlier in after and later in after:
            after[earlier].add(later)

    for requirer, needed in edges:
        first(requirer, needed)
    versions: dict[str, list[int]] = {}
    for artifact_id, version in chosen:
        versions.setdefault(artifact_id, []).append(version)
    for artifact_id, numbers in versions.items():
        numbers.sort()
        for lower, higher in zip(numbers, numbers[1:], strict=False):
            first((artifact_id, lower), (artifact_id, higher))
    for key, row in chosen.items():
        if row["superseded_by"]:
            first(key, _split_ref(row["superseded_by"]))
    for reader, read in reads:
        first(reader, read)

    # The groups are the strongly connected parts of that order (Tarjan's, iterative).
    index: dict[tuple[str, int], int] = {}
    low: dict[tuple[str, int], int] = {}
    stack: list[tuple[str, int]] = []
    on_stack: set[tuple[str, int]] = set()
    group_of: dict[tuple[str, int], int] = {}
    groups: list[list[tuple[str, int]]] = []
    for root in sorted(chosen, key=rank):
        if root in index:
            continue
        index[root] = low[root] = len(index)
        stack.append(root)
        on_stack.add(root)
        walk = [(root, iter(sorted(after[root], key=rank)))]
        while walk:
            node, laters = walk[-1]
            for later in laters:
                if later not in index:
                    index[later] = low[later] = len(index)
                    stack.append(later)
                    on_stack.add(later)
                    walk.append((later, iter(sorted(after[later], key=rank))))
                    break
                if later in on_stack:
                    low[node] = min(low[node], index[later])
            else:
                walk.pop()
                if walk:
                    low[walk[-1][0]] = min(low[walk[-1][0]], low[node])
                if low[node] == index[node]:
                    members = []
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        group_of[member] = len(groups)
                        members.append(member)
                        if member == node:
                            break
                    groups.append(sorted(members, key=rank))

    waiting = [0] * len(groups)
    later_groups: list[set[int]] = [set() for _ in groups]
    for earlier, laters in after.items():
        for later in laters:
            a, b = group_of[earlier], group_of[later]
            if a != b and b not in later_groups[a]:
                later_groups[a].add(b)
                waiting[b] += 1
    ready = [(rank(groups[g][0]), g) for g, count in enumerate(waiting) if count == 0]
    heapq.heapify(ready)
    ordered: list[list[StoreRow]] = []
    while ready:
        _, g = heapq.heappop(ready)
        ordered.append([chosen[key] for key in groups[g]])
        for later in later_groups[g]:
            waiting[later] -= 1
            if waiting[later] == 0:
                heapq.heappush(ready, (rank(groups[later][0]), later))
    return ordered


@dataclass
class _Holds:
    """What holds a version, read once, so a sweep can walk it again without a read.

    ``roots`` hold whatever ``current`` (each caller-named id's current value) is not
    told to leave out; ``inputs``, ``canonical`` and ``required`` are the edges a hold
    follows.
    """

    roots: list[tuple[str, int]]
    current: set[tuple[str, int]]
    inputs: dict[tuple[str, int], str]
    canonical: dict[tuple[str, int], tuple[str, int]]
    required: dict[tuple[str, int], list[tuple[str, int]]]
    _read: dict[tuple[str, int], list[tuple[str, int]]] = field(default_factory=dict)

    def read_by(self, node: tuple[str, int]) -> list[tuple[str, int]]:
        """The versions *node*'s recorded inputs name."""
        if node not in self._read:
            # Parsed as the lineage walk parses it, so that what GC protects and what a
            # publication's chain will follow cannot drift apart: a name-URI edge records
            # the concrete version it read in its value, and that ancestor is as reachable
            # as any other. Anything else is a table or an external leaf.
            recorded_inputs = self.inputs.get(node)
            edges = json.loads(recorded_inputs) if recorded_inputs else {}
            self._read[node] = [
                ancestor
                for uri, recorded in edges.items()
                if (ancestor := _ancestor_of(uri, recorded)) is not None
            ]
        return self._read[node]

    def reachable(
        self,
        not_current: Collection[tuple[str, int]] = (),
        also: Collection[tuple[str, int]] = (),
    ) -> set[tuple[str, int]]:
        """Every version held, with its whole chain, the current values in *not_current*
        not counting as roots, and those in *also* counting as current values."""
        reachable: set[tuple[str, int]] = set()
        pending = [
            *self.roots,
            *(key for key in self.current if key not in not_current),
            *also,
        ]
        while pending:
            node = pending.pop()
            if node in reachable:
                continue
            reachable.add(node)
            if node in self.canonical:
                pending.append(self.canonical[node])
            pending += self.required.get(node, ())
            pending += self.read_by(node)
        return reachable


def _declared_content_type(transform_spec: str | None) -> str:
    """The ``content_type`` a version's transform params declare, or ``""`` for none."""
    spec = parse_transform_spec(transform_spec)
    content_type = spec.params.get("content_type") if spec is not None else None
    return content_type if isinstance(content_type, str) else ""


# The states whose row is a result: readable, so it needs bytes.
_RESULT_STATES = ("ready", "superseded")


def _like_literal(text: str) -> str:
    """``text`` escaped for ``LIKE ... ESCAPE '\\'``: its ``_`` and ``%`` match only themselves."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _starts_with(column: str) -> str:
    """SQL true when *column* starts with the next two parameters, both the prefix.

    Exact and case-sensitive on both backends, where SQLite's ``LIKE`` ignores ASCII case.
    """
    return f"substr({column}, 1, length(?)) = ?"


@dataclass(frozen=True)
class ArtifactVersion:
    """Immutable artifact version metadata.

    ``state`` is ``building``, ``ready``, ``superseded`` or ``failed``.
    ``transform_spec`` is opaque to the server. ``input_versions`` is a JSON map of
    input URI to version (a snapshot id for tables, ``id@v=N`` for artifacts), used
    for staleness. ``content_sha256`` lets two runs be compared output by output
    without rereading blobs.
    """

    id: str
    version: int
    state: str  # "building" | "ready" | "superseded" | "failed"
    provenance_hash: str
    schema_json: str | None = None
    row_count: int | None = None
    byte_size: int | None = None
    created_at: float | None = None
    transform_spec: str | None = None
    input_versions: str | None = None  # JSON: {"uri": "version_string", ...}
    tenant: str | None = None  # Tenant ID for multi-tenant isolation
    principal: str | None = None  # Principal ID that created this artifact
    # SHA-256 of the stored bytes, recorded at finalize. None on rows written
    # before the column existed, until something asks (``content_digest``).
    content_sha256: str | None = None
    # The release that made this version current, and the bound computation it belongs
    # to (ADR 002 §7.1); None for rows from before releases.
    release_id: str | None = None
    computation_key: str | None = None

    @cached_property
    def spec(self) -> TransformSpec | None:
        """``transform_spec`` parsed, or ``None`` when absent or unreadable."""
        return parse_transform_spec(self.transform_spec)

    @property
    def params(self) -> dict[str, Any]:
        """The spec's params, or ``{}`` without a readable spec."""
        spec = self.spec
        return spec.params if spec is not None else {}


_VERSION_FIELDS = (
    "id",
    "version",
    "state",
    "provenance_hash",
    "schema_json",
    "row_count",
    "byte_size",
    "created_at",
    "transform_spec",
    "input_versions",
    "tenant",
    "principal",
    "content_sha256",
    "release_id",
    "computation_key",
)
# The SELECT list of an ArtifactVersion; a new column is added here and in the dataclass.
_VERSION_COLUMNS = ", ".join(_VERSION_FIELDS)
_VERSION_COLUMNS_AV = ", ".join("av." + field for field in _VERSION_FIELDS)


def _version_from_row(row: StoreRow) -> ArtifactVersion:
    """An ``ArtifactVersion`` from a row holding ``_VERSION_FIELDS``, by name."""
    return ArtifactVersion(**{field: row[field] for field in _VERSION_FIELDS})


class AuditEntry(TypedDict):
    """A ``registry_audit`` row: what :meth:`ArtifactStore.read_audit` and
    :meth:`~ArtifactStore.read_events` return."""

    seq: int
    at: float
    actor: str | None
    action: str
    name: str | None
    alias: str | None
    artifact_id: str | None
    from_artifact_id: str | None
    from_version: int | None
    to_version: int | None
    key: str | None
    value: str | None
    tenant: str


class AliasChange(TypedDict):
    """A protected alias's change, as approving or rejecting it returns it."""

    name: str
    alias: str
    action: str  # "set" or "delete"
    artifact_id: str | None
    version: int | None
    requested_by: str | None


_CHANGE_FIELDS = ("name", "alias", "action", "artifact_id", "version", "requested_by")


def _is_change(pending: Mapping[str, object], reviewed: Mapping[str, object]) -> bool:
    """Whether *pending* (a ``registry_pending`` row) is the request *reviewed* describes:
    the same alias, action, target and requester, and, as listed, the same request."""
    return all(pending[field] == reviewed.get(field) for field in _CHANGE_FIELDS) and all(
        pending[field] == reviewed[field]
        for field in ("requested_at", "tenant")
        if field in reviewed
    )


def _replaced(name: str, alias: str, pending: Mapping[str, object]) -> str:
    target = (
        f"{pending['artifact_id']}@v={pending['version']}"
        if pending["action"] == "set"
        else "a delete"
    )
    by = pending["requested_by"] if pending["requested_by"] is not None else "a request"
    return (
        f"The pending change for alias '{name}@{alias}' is no longer the one reviewed: "
        f"{by} now asks for {target}"
    )


class PendingChange(AliasChange):
    """A change waiting for approval, as :meth:`ArtifactStore.list_pending_changes` lists it."""

    requested_at: float
    tenant: str


class RetentionRoot(TypedDict):
    """A retention root: what :meth:`ArtifactStore.retain` made, or
    :meth:`~ArtifactStore.retention_roots` lists."""

    artifact_id: str
    version: int
    kind: str
    holder: str
    tenant: str
    created_by: str | None
    created_at: float


class CollectedVersion(TypedDict):
    """A version a dry run would collect."""

    artifact_id: str
    version: int
    byte_size: int
    last_used_at: float | None


class GcResult(TypedDict):
    """What :meth:`ArtifactStore.garbage_collect` did, or with ``dry_run`` would do."""

    deleted_count: int
    deleted_bytes: int
    store_bytes: int
    # Why a store stays over a cap: bytes left that no policy may take (current values
    # and what they hold), and bytes the min_idle_seconds floor kept, with what those keep.
    current_bytes: int
    recent_bytes: int
    dry_run: bool
    collected: NotRequired[list[CollectedVersion]]  # with dry_run only


class StoreStats(TypedDict):
    """Version counts by state, bytes, rows and names: :meth:`ArtifactStore.stats`."""

    total_versions: int
    ready_versions: int
    building_versions: int
    superseded_versions: int
    failed_versions: int
    total_bytes: int
    total_rows: int
    name_count: int


class StoreUsage(StoreStats):
    """:meth:`ArtifactStore.get_usage`: the stats, ids, unnamed versions and the span."""

    unique_artifacts: int
    unreferenced_count: int
    oldest_artifact: float | None
    newest_artifact: float | None


class VerifyFinding(TypedDict):
    """A version :meth:`ArtifactStore.verify_artifacts` found wrong."""

    artifact_id: str
    version: int
    state: str
    problem: str  # missing_blob, invalid_stream, row_count_mismatch or digest_mismatch
    detail: str


@dataclass(frozen=True)
class StagedVersion:
    """A ``building`` version whose bytes are written, waiting to be made ready."""

    artifact_id: str
    version: int
    schema_json: str
    row_count: int | None  # None: the writer does not know it
    byte_size: int
    content_sha256: str


@dataclass(frozen=True)
class ImportedArtifact:
    """Where an imported record landed in the destination store.

    ``id`` and ``version`` may differ from the caller's when the store already
    holds the computation under another id; a caller copying a chain must point
    descendants at these. ``written`` is False for either no-op.
    """

    id: str
    version: int
    written: bool

    @property
    def ref(self) -> str:
        """The ``id@v=N`` form lineage edges are recorded in."""
        return f"{self.id}@v={self.version}"


@dataclass(frozen=True)
class Publication:
    """An opt-in public read grant for one artifact version.

    ``token`` is an unguessable secret and the only credential for the
    unauthenticated reader. The store keeps only its SHA-256, ``id``, so
    ``token`` is set only when the grant is minted or looked up by it, and
    is empty otherwise. The version binding is permanent. ``content_sha256``
    is the digest of the bytes as published, the basis of the page's integrity
    claim. ``revoked_at`` is set on withdrawal; the row survives so the token is
    never reissued. ``authors`` (ordered ``{"name", "orcid", "affiliation"}``) is
    the byline when set, else ``published_by``. ``external_ids`` holds
    ``{"scheme", "value"}`` entries such as a DOI.
    """

    token: str
    artifact_id: str
    version: int
    tenant: str = ""
    title: str | None = None
    published_at: float = 0.0
    published_by: str | None = None
    content_sha256: str | None = None
    revoked_at: float | None = None
    authors: tuple[dict[str, str], ...] = ()
    external_ids: tuple[dict[str, str], ...] = ()
    id: str = ""

    @property
    def is_active(self) -> bool:
        return self.revoked_at is None


@dataclass(frozen=True)
class ArtifactName:
    """Mutable name pointer to an artifact version.

    Unique per ``(tenant, name)``, so tenants can reuse names.
    """

    name: str
    artifact_id: str
    version: int
    updated_at: float
    tenant: str | None = None  # Tenant ID for multi-tenant isolation


@dataclass(frozen=True)
class ArtifactAlias:
    """An intent pointer (champion, candidate, ...) on a registry name.

    A name can hold many aliases; every move is recorded in the append-only
    registry audit.
    """

    name: str
    alias: str
    artifact_id: str
    version: int
    updated_at: float
    tenant: str | None = None


@dataclass(frozen=True)
class InputChange:
    """A change in one input dependency: the version used at build vs. the current one."""

    input_uri: str
    old_version: str
    new_version: str

    def __str__(self) -> str:
        return f"{self.input_uri}: {self.old_version} → {self.new_version}"


@dataclass
class NameStatus:
    """Status for a named artifact, including staleness and which inputs changed."""

    name: str
    artifact_uri: str
    artifact_id: str
    version: int
    state: str
    updated_at: float
    input_versions: dict[str, str]
    is_stale: bool = False
    stale_reason: str | None = None
    changed_inputs: list[InputChange] | None = None


# --- Artifact store ---

# Schema evolution. The constants above always describe the *latest* shape; the migrations describe
# the path to it from the baseline. A fresh database is created from the constants and stamped
# latest, so it never runs a migration; an existing one is stamped at the baseline and walks
# forward. ``TestMigrationsProduceTheConstantsShape`` keeps the two from drifting.
#
# The ad-hoc migrations further down are SQLite-only (PRAGMA, sqlite_master) and only bring legacy
# SQLite databases up to the baseline.

_SCHEMA_VERSION_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at REAL NOT NULL
);
"""

_VALIDATORS: dict[str, Callable[[bytes], int | None]] = {}


def register_validator(content_type: str, validate: Callable[[bytes], int | None]) -> None:
    """Teach :meth:`ArtifactStore.verify_artifacts` to check blobs of one declared content type.

    *validate* takes the bytes and returns the row count they hold (``None`` when the
    type has no rows), or raises ``ValueError`` for bytes that do not parse. The ledger
    records the content type per version and knows nothing of the formats; the
    application registers a validator per format at startup, and a type without one is
    checked for its digest only, streamed. A blob of a type with one is read whole into
    memory for it.
    """
    _VALIDATORS[content_type] = validate


# The shape every database had before this mechanism existed.
_BASELINE_SCHEMA_VERSION = 0


@dataclass(frozen=True)
class _Migration:
    """One forward schema step, applied at most once per database; there is no down-migration."""

    version: int
    description: str
    apply: Callable[[StoreConnection, SqlDialect], None]


def _add_content_sha256(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Add the nullable ``content_sha256`` column.

    Nullable so the migration need not read every blob: ``finalize_artifact``
    fills it for new rows and ``content_digest`` fills older ones on demand.
    """
    if not dialect.column_exists(conn, "artifact_versions", "content_sha256"):
        conn.execute("ALTER TABLE artifact_versions ADD COLUMN content_sha256 TEXT")


def _in_tenant(column: str, include_tenantless: bool) -> str:
    """A condition on *column* for one tenant's rows (its one parameter), with the legacy
    tenantless rows when *include_tenantless*: ``''``, or NULL, which a legacy SQLite
    column still admits after the open that normalized it."""
    if include_tenantless:
        return f"({column} = ? OR {column} = '' OR {column} IS NULL)"
    return f"{column} = ?"


def _name_from_row(row: StoreRow) -> ArtifactName:
    return ArtifactName(
        name=row["name"],
        artifact_id=row["artifact_id"],
        version=row["version"],
        updated_at=row["updated_at"],
        tenant=row["tenant"] or None,
    )


def _alias_from_row(row: StoreRow) -> ArtifactAlias:
    return ArtifactAlias(
        name=row["name"],
        alias=row["alias"],
        artifact_id=row["artifact_id"],
        version=row["version"],
        updated_at=row["updated_at"],
        tenant=row["tenant"] or None,
    )


def _json_entries(raw: str | None) -> tuple[dict[str, str], ...]:
    """A stored JSON list back into entries, or empty for anything else.

    Rows predating the columns hold NULL; malformed values are read defensively
    here once rather than at every consumer.
    """
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except ValueError:
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(
        {str(k): str(v) for k, v in entry.items()} for entry in parsed if isinstance(entry, dict)
    )


def _clean_entries(
    entries: list[dict[str, str]] | None, fields: tuple[str, ...]
) -> tuple[dict[str, str], ...]:
    """Keep the known fields of each entry, in order, dropping empty values.

    So a missing ORCID never renders as ``"None"``.
    """
    cleaned: list[dict[str, str]] = []
    for entry in entries or []:
        kept = {field: str(entry[field]).strip() for field in fields if entry.get(field)}
        if kept:
            cleaned.append(kept)
    return tuple(cleaned)


def _json_or_none(entries: tuple[dict[str, str], ...]) -> str | None:
    """Store NULL rather than ``[]``, so an empty list and never-set read the same."""
    return json.dumps([dict(entry) for entry in entries]) if entries else None


def _add_publication_credits(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Add nullable ``authors`` and ``external_ids`` to publications.

    Not backfilled: ``published_by`` stays the byline for older publications.
    """
    for column in ("authors", "external_ids"):
        if not dialect.column_exists(conn, "artifact_publications", column):
            conn.execute(f"ALTER TABLE artifact_publications ADD COLUMN {column} TEXT")


_PUBLICATION_ID = re.compile(r"[0-9a-f]{64}")


def publication_id(token: str) -> str:
    """What the store keeps for a publication token: its SHA-256 hex digest.

    A copy of the database, a backup or a read of the file then holds no working link.
    """
    return hashlib.sha256(token.encode()).hexdigest()


def publication_key(token_or_id: str) -> str:
    """The stored key for a raw token, or for a publication id given as is.

    A raw token (43 base64url characters) is never 64 hex digits, so the two cannot
    be confused. Only routes behind authentication may take an id: on a public route
    the id would work as the link.
    """
    return token_or_id if _PUBLICATION_ID.fullmatch(token_or_id) else publication_id(token_or_id)


def _hash_publication_tokens(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Replace every stored publication token, and its audit entries, with its SHA-256.

    Links already handed out keep working: a lookup hashes the token it is given.
    """
    del dialect
    rows = conn.execute("SELECT token FROM artifact_publications").fetchall()
    for token in [row["token"] for row in rows]:
        if _PUBLICATION_ID.fullmatch(token):
            continue
        hashed = publication_id(token)
        conn.execute("UPDATE artifact_publications SET token = ? WHERE token = ?", (hashed, token))
    # One pass by seq: (key, value) has no index, so a lookup per publication scans the audit
    # table each time, under the schema lock at startup.
    audit = conn.execute("SELECT seq, value FROM registry_audit WHERE key = 'token'").fetchall()
    for row in audit:
        if row["value"] and not _PUBLICATION_ID.fullmatch(row["value"]):
            conn.execute(
                "UPDATE registry_audit SET value = ? WHERE seq = ?",
                (publication_id(row["value"]), row["seq"]),
            )


def _add_pins(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Add pins, so a platform can hold a chain the store has no other reason to keep."""
    conn.execute(
        dialect.adapt_ddl(
            """
            CREATE TABLE IF NOT EXISTS artifact_pins (
                artifact_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                reason TEXT NOT NULL,
                tenant TEXT NOT NULL DEFAULT '',
                pinned_by TEXT,
                pinned_at REAL NOT NULL,
                PRIMARY KEY (artifact_id, version, reason)
            )
            """
        )
    )
    conn.execute(
        dialect.adapt_ddl("CREATE INDEX IF NOT EXISTS idx_pins_tenant ON artifact_pins(tenant)")
    )


def _add_blob_attempt(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Add the nullable ``blob_attempt`` column: which build attempt's bytes a version reads.

    NULL means the shared ``(id, version)`` key; only transform builds write
    per-attempt blobs.
    """
    if not dialect.column_exists(conn, "artifact_versions", "blob_attempt"):
        conn.execute("ALTER TABLE artifact_versions ADD COLUMN blob_attempt TEXT")


def _add_import_staging(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Give an import somewhere to find bytes uploaded ahead of its record."""
    conn.execute(
        dialect.adapt_ddl(
            """
            CREATE TABLE IF NOT EXISTS import_staging (
                tenant TEXT NOT NULL DEFAULT '',
                content_sha256 TEXT NOT NULL,
                byte_size INTEGER NOT NULL,
                staged_at REAL NOT NULL,
                PRIMARY KEY (tenant, content_sha256)
            )
            """
        )
    )


_STAGING_KEY = "tenant, content_sha256, blob_token"
_ONE_STAGING = "WHERE tenant = ? AND content_sha256 = ? AND blob_token = ?"
_IMPORT_STAGING_DDL = f"""
CREATE TABLE IF NOT EXISTS import_staging (
    tenant TEXT NOT NULL DEFAULT '',
    content_sha256 TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    staged_at REAL NOT NULL,
    blob_token TEXT NOT NULL DEFAULT '',  -- its blob key; '' = the digest's (migration 21)
    state TEXT NOT NULL DEFAULT 'ready',  -- uploading, ready (an import reads it), ending
    PRIMARY KEY ({_STAGING_KEY})
)"""


def _add_staging_tokens(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Each staging's row keyed by its token too, so an upload's row is written before
    its bytes beside the staging it may join; a row from before has the digest's shared
    key (``''``) and is ready.

    Postgres adds the columns and swaps the constraint; SQLite cannot change a primary
    key, so it copies the table.
    """
    if dialect.name != "sqlite":
        for column, declaration in (
            ("blob_token", "TEXT NOT NULL DEFAULT ''"),
            ("state", "TEXT NOT NULL DEFAULT 'ready'"),
        ):
            if not dialect.column_exists(conn, "import_staging", column):
                conn.execute(f"ALTER TABLE import_staging ADD COLUMN {column} {declaration}")
        conn.execute("ALTER TABLE import_staging DROP CONSTRAINT IF EXISTS import_staging_pkey")
        conn.execute(f"ALTER TABLE import_staging ADD PRIMARY KEY ({_STAGING_KEY})")
        return
    conn.execute(_IMPORT_STAGING_DDL.replace("import_staging", "import_staging_keyed", 1))
    columns = "tenant, content_sha256, byte_size, staged_at"
    conn.execute(
        f"INSERT INTO import_staging_keyed ({columns}) SELECT {columns} FROM import_staging"
    )
    conn.execute("DROP TABLE import_staging")
    conn.execute("ALTER TABLE import_staging_keyed RENAME TO import_staging")


_HIGH_WATER_DDL = """
CREATE TABLE IF NOT EXISTS artifact_high_water (
    id TEXT PRIMARY KEY,
    version INTEGER NOT NULL
)"""


# Where a version once named outlives its delete: a set, move or delete of a reference
# or a tag (its audit rows, a pending change), a publication, and a requirer's edge.
_NAMED_VERSIONS = (
    "SELECT artifact_id AS id, to_version AS version FROM registry_audit "
    "WHERE artifact_id IS NOT NULL AND to_version IS NOT NULL",
    "SELECT from_artifact_id AS id, from_version AS version FROM registry_audit "
    "WHERE from_artifact_id IS NOT NULL AND from_version IS NOT NULL",
    "SELECT artifact_id AS id, from_version AS version FROM registry_audit "
    "WHERE from_artifact_id IS NULL AND artifact_id IS NOT NULL AND from_version IS NOT NULL",
    "SELECT artifact_id AS id, version FROM registry_pending "
    "WHERE artifact_id IS NOT NULL AND version IS NOT NULL",
    "SELECT artifact_id AS id, version FROM artifact_publications",
    # An edge may name a version never made, so only one of the tenant still holding the
    # id counts, and only a number a store could reach.
    "SELECT e.to_artifact_id AS id, e.to_version AS version FROM retention_edges e "
    "WHERE e.to_version < 2147483647 AND EXISTS (SELECT 1 FROM artifact_versions v "
    "WHERE v.id = e.to_artifact_id AND v.tenant = e.tenant)",
)
_NAMED_VERSION_TABLES = ("registry_audit", "registry_pending", "artifact_publications")


def _add_high_water(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Each id's highest deleted version, below which no new version is numbered; for a
    delete from before it, the highest version the store still names above the id's
    rows."""
    conn.execute(dialect.adapt_ddl(_HIGH_WATER_DDL))
    # Tables made by the constants on SQLite, which a store this old may lack.
    if not all(dialect.schema_exists(conn, table) for table in _NAMED_VERSION_TABLES):
        return
    conn.execute(
        "INSERT INTO artifact_high_water (id, version) "
        f"SELECT n.id, MAX(n.version) FROM ({' UNION ALL '.join(_NAMED_VERSIONS)}) n "
        "GROUP BY n.id HAVING MAX(n.version) > COALESCE("
        "(SELECT MAX(v.version) FROM artifact_versions v WHERE v.id = n.id), 0)"
    )


# How stale ``last_used_at`` may get before a use writes it again: recording
# every read would turn reads into writes, and a hot artifact costs one UPDATE
# per interval this way. A sweep adds it to its recent-use floor, because the
# recorded time can be this far behind the last real use.
_USE_RESOLUTION_SECONDS = 300.0

# Versions garbage_collect deletes per transaction, at most, and for how long at most it
# claims in one (a group is never split); how long it leaves SQLite's write lock free
# between them.
_GC_DELETE_BATCH = 1000
_GC_BATCH_SECONDS = 0.25
_GC_BATCH_PAUSE_SECONDS = 0.1

# A required edge that holds the version ``av`` against cleanup_failed. Any edge, as the
# sweep's holds over-protect: a failed requirer may yet be filled by an import, and one
# of another tenant would point at a number the id's tenant may hand out again.
_REQUIREMENT_SQL = """SELECT 1 FROM retention_edges e
    WHERE e.to_artifact_id = av.id AND e.to_version = av.version"""

# How long a temp file goes untouched before a sweep takes it for a dead write's.
_ABANDONED_WRITE_SECONDS = 3600.0

# A sweep over its byte cap collects down to this fraction of it, so the next
# write does not put it straight back over (the row-group cache does the same).
_EVICT_TO_FRACTION = 0.8

# A canonical uuid4, the shape of every id the store mints (``uuid.uuid4()``).
_MINTED_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")


def _add_use_and_minted(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Add ``last_used_at`` and ``minted``, which retention keys on.

    ``last_used_at`` NULL reads as ``created_at``. Existing rows start their idle
    clock at the upgrade, since earlier releases recorded no use and a result used
    yesterday would otherwise look as old as its creation. ``minted`` marks an id the
    store made up for one computation, whose latest version may be collected.
    Existing rows are backfilled by shape: uuid4 ids are minted, ``nb_...`` ids are
    not, so a caller-chosen uuid-shaped id may be recomputed after a long idle.
    """
    if not dialect.column_exists(conn, "artifact_versions", "last_used_at"):
        conn.execute(f"ALTER TABLE artifact_versions ADD COLUMN last_used_at {dialect.float_type}")
        conn.execute("UPDATE artifact_versions SET last_used_at = ?", (time.time(),))
    if not dialect.column_exists(conn, "artifact_versions", "minted"):
        conn.execute(
            "ALTER TABLE artifact_versions "
            f"ADD COLUMN minted {dialect.integer_type} NOT NULL DEFAULT 0"
        )
        ids = [row["id"] for row in conn.execute("SELECT DISTINCT id FROM artifact_versions")]
        for artifact_id in ids:
            if _MINTED_ID.fullmatch(artifact_id):
                conn.execute("UPDATE artifact_versions SET minted = 1 WHERE id = ?", (artifact_id,))


def _add_superseded_by(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Add the nullable ``superseded_by`` column: the canonical version whose bytes a
    version overtaken by a duplicate build reads, having dropped its own blob."""
    if not dialect.column_exists(conn, "artifact_versions", "superseded_by"):
        conn.execute("ALTER TABLE artifact_versions ADD COLUMN superseded_by TEXT")


def _notebook_workers_moved(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Migration 9 once created the notebook worker tables. They belong to the consumer
    now, which creates them itself; the number stays so every database's
    ``schema_version`` row keeps its meaning."""


# At most one live link per version, so one revocation withdraws it. Partial, because revoked rows
# stay forever and a version may be published again after one.
_ACTIVE_PUBLICATION_INDEX_SQL = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_publications_active "
    "ON artifact_publications(artifact_id, version, tenant) WHERE revoked_at IS NULL"
)


def _one_active_publication(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Revoke all but the oldest active publication of each version, then index that.

    Two concurrent publishes could mint two live links; the oldest is the likeliest
    to be cited. Each revocation is audited as a ``withdraw``, as an unpublish is.
    """
    duplicates = conn.execute(
        """
        SELECT token, artifact_id, version, tenant FROM artifact_publications p
        WHERE revoked_at IS NULL AND EXISTS (
            SELECT 1 FROM artifact_publications q
            WHERE q.artifact_id = p.artifact_id AND q.version = p.version
              AND q.tenant = p.tenant AND q.revoked_at IS NULL
              AND (q.published_at < p.published_at
                   OR (q.published_at = p.published_at AND q.token < p.token))
        )
        """
    ).fetchall()
    if duplicates and dialect.name != "sqlite":
        # As _serialize_audit: seq order must be commit order for a follower of the audit.
        dialect.begin_write(conn, _AUDIT_KEY)
    now = time.time()
    for row in duplicates:
        conn.execute(
            "UPDATE artifact_publications SET revoked_at = ? WHERE token = ?", (now, row["token"])
        )
        conn.execute(
            "INSERT INTO registry_audit (at, action, artifact_id, to_version, key, value, tenant) "
            "VALUES (?, 'withdraw', ?, ?, 'token', ?, ?)",
            (now, row["artifact_id"], row["version"], row["token"], row["tenant"]),
        )
    conn.execute(_ACTIVE_PUBLICATION_INDEX_SQL)


def _first_boot_missing(conn: StoreConnection) -> frozenset[str]:
    """What a SQLite first boot makes that this ledger lacks, by name."""
    present = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master")}
    return _FIRST_BOOT_OBJECTS - present


def _nothing(conn: StoreConnection, dialect: SqlDialect) -> None:
    """A step whose work now belongs to a consumer; the version number is kept."""
    del conn, dialect


def _add_retention(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Retention as data: roots say why a version is kept, edges what it needs (ADR 002 §7.4).

    Pins become roots of kind ``pin`` and their table goes. Edges start empty: the
    application writes what its existing compound versions require, and records in
    ``store_upgrades`` that it has.

    Statement by statement rather than one script, so the migration lock holds
    throughout (``executescript`` commits first), and idempotent, so two processes
    opening the same old store both come out at the same place.
    """
    for statement in _RETENTION_DDL:
        conn.execute(dialect.adapt_ddl(statement))
    if dialect.schema_exists(conn, "artifact_pins"):
        conn.execute(
            "INSERT INTO retention_roots "
            "(tenant, kind, holder, artifact_id, version, created_at, created_by) "
            "SELECT tenant, 'pin', reason, artifact_id, version, pinned_at, pinned_by "
            "FROM artifact_pins WHERE true "
            # No conflict target: on SQLite the table may already carry migration 17's key.
            "ON CONFLICT DO NOTHING"
        )
        conn.execute("DROP TABLE IF EXISTS artifact_pins")


_RETENTION_DDL: tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS retention_roots (
        tenant TEXT NOT NULL DEFAULT '',
        kind TEXT NOT NULL,
        holder TEXT NOT NULL,
        artifact_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        created_at REAL NOT NULL,
        created_by TEXT,
        PRIMARY KEY (kind, holder, artifact_id, version)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_retention_roots_version "
    "ON retention_roots(artifact_id, version)",
    "CREATE INDEX IF NOT EXISTS idx_retention_roots_tenant ON retention_roots(tenant)",
    """CREATE TABLE IF NOT EXISTS retention_edges (
        tenant TEXT NOT NULL DEFAULT '',
        from_artifact_id TEXT NOT NULL,
        from_version INTEGER NOT NULL,
        to_artifact_id TEXT NOT NULL,
        to_version INTEGER NOT NULL,
        PRIMARY KEY (from_artifact_id, from_version, to_artifact_id, to_version)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_retention_edges_to "
    "ON retention_edges(to_artifact_id, to_version)",
    "CREATE TABLE IF NOT EXISTS store_upgrades (name TEXT PRIMARY KEY, applied_at REAL NOT NULL)",
)


def _add_graph(conn: StoreConnection, dialect: SqlDialect) -> None:
    """The structural graph (ADR 002 §6) and the node a version was produced by.

    ``definition_id`` is nullable and unindexed by the migration's reading of
    old rows: the application reconstructs nodes for them as its own upgrade step
    (``store_upgrades``), as it did for folder edges.
    """
    for statement in GRAPH_DDL:
        conn.execute(dialect.adapt_ddl(statement))
    if not dialect.column_exists(conn, "artifact_versions", "definition_id"):
        conn.execute("ALTER TABLE artifact_versions ADD COLUMN definition_id TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_versions_definition ON artifact_versions(definition_id)"
    )


def _add_releases(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Releases (ADR 002 §7.2) and the two columns that tie a version to its event and key."""
    for statement in RELEASE_DDL:
        conn.execute(dialect.adapt_ddl(statement))
    for column in ("release_id", "computation_key"):
        if not dialect.column_exists(conn, "artifact_versions", column):
            conn.execute(f"ALTER TABLE artifact_versions ADD COLUMN {column} TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_versions_release ON artifact_versions(release_id)")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_versions_computation ON artifact_versions(computation_key)"
    )


def _add_node_links(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Links between nodes (ADR 002 §6.3 ``reconstructed_from``); outside every id."""
    for statement in LINK_DDL:
        conn.execute(dialect.adapt_ddl(statement))


def _reorder_link_target_index(conn: StoreConnection, dialect: SqlDialect) -> None:
    """``idx_node_links_target`` led with the relation, so ``linked_from`` without one
    probed only the scope; rebuilt to lead with the target."""
    conn.execute("DROP INDEX IF EXISTS idx_node_links_target")
    conn.execute(dialect.adapt_ddl(LINK_TARGET_INDEX))


# The versions reading a canonical's bytes, which a delete or a sweep asks per row.
_POINTER_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_versions_superseded_by "
    "ON artifact_versions(superseded_by) WHERE superseded_by IS NOT NULL"
)


def _index_pointers(conn: StoreConnection, dialect: SqlDialect) -> None:
    """``superseded_by`` indexed: a sweep asked each row's pointers by scanning every version."""
    conn.execute(_POINTER_INDEX_SQL)


# The versions sharing a blob key, which a delete asks before the blob goes; and the
# versions holding given bytes, which a finalize asks for a key to share.
_SHARED_KEY_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_versions_blob_of "
    "ON artifact_versions(blob_of) WHERE blob_of IS NOT NULL"
)
_CONTENT_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_versions_content "
    "ON artifact_versions(content_sha256, byte_size) WHERE content_sha256 IS NOT NULL"
)


def _add_blob_of(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Add the nullable ``blob_of`` column: the blob key whose bytes a version reads,
    another version's, in place of a copy of its own; indexed with the digests."""
    if not dialect.column_exists(conn, "artifact_versions", "blob_of"):
        conn.execute("ALTER TABLE artifact_versions ADD COLUMN blob_of TEXT")
    conn.execute(_SHARED_KEY_INDEX_SQL)
    conn.execute(_CONTENT_INDEX_SQL)


# What holds a version, which every chunk of a sweep's claim asks by (artifact_id,
# version) (_held_among): unindexed, each chunk scanned all three tables. Pending changes
# hold only as _HOLD_SOURCES says, so only those are indexed.
_NAME_VERSION_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_names_version ON artifact_names(artifact_id, version)"
)
_REFERENCE_VERSION_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_aliases_version ON artifact_aliases(artifact_id, version)",
    "CREATE INDEX IF NOT EXISTS idx_pending_version ON registry_pending(artifact_id, version) "
    "WHERE action = 'set' AND artifact_id IS NOT NULL",
)


def _index_holds(conn: StoreConnection, dialect: SqlDialect) -> None:
    """Names, aliases and pending changes indexed by the version they hold."""
    # A ledger a killed 0.4.0 first boot left without its names table gets the table,
    # and this index with it, from the repair after the migrations.
    if dialect.schema_exists(conn, "artifact_names"):
        conn.execute(_NAME_VERSION_INDEX_SQL)
    for ddl in _REFERENCE_VERSION_INDEX_SQL:
        conn.execute(ddl)


_ROOTS_KEY = "tenant, kind, holder, artifact_id, version"


def _key_roots_by_tenant(conn: StoreConnection, dialect: SqlDialect) -> None:
    """``retention_roots`` keyed by tenant too: two tenants holding one shared version
    under one holder hold two roots, each its own to list and release.

    Postgres swaps the constraint; SQLite cannot change a primary key, so it copies
    the table. Both are one transaction under the migration lock.
    """
    if dialect.name != "sqlite":
        conn.execute("ALTER TABLE retention_roots DROP CONSTRAINT IF EXISTS retention_roots_pkey")
        conn.execute(f"ALTER TABLE retention_roots ADD PRIMARY KEY ({_ROOTS_KEY})")
        return
    conn.execute(
        """CREATE TABLE retention_roots_keyed (
        tenant TEXT NOT NULL DEFAULT '',
        kind TEXT NOT NULL,
        holder TEXT NOT NULL,
        artifact_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        created_at REAL NOT NULL,
        created_by TEXT,
        PRIMARY KEY (tenant, kind, holder, artifact_id, version)
    )"""
    )
    columns = f"{_ROOTS_KEY}, created_at, created_by"
    conn.execute(
        f"INSERT INTO retention_roots_keyed ({columns}) SELECT {columns} FROM retention_roots"
    )
    conn.execute("DROP TABLE retention_roots")
    conn.execute("ALTER TABLE retention_roots_keyed RENAME TO retention_roots")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_retention_roots_version "
        "ON retention_roots(artifact_id, version)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_retention_roots_tenant ON retention_roots(tenant)")


def _index_open_builds(conn: StoreConnection, dialect: SqlDialect) -> None:
    """``idx_build_computation`` widened to ``idx_build_open``, where a ``BuildStore`` has
    made its table; one made later, or given the column later, is born with the index."""
    if not dialect.schema_exists(conn, "artifact_builds") or not dialect.column_exists(
        conn, "artifact_builds", "computation_key"
    ):
        return
    conn.execute("DROP INDEX IF EXISTS idx_build_computation")
    conn.execute(OPEN_BUILD_INDEX_SQL)


_MIGRATIONS: list[_Migration] = [
    _Migration(1, "artifact_versions.content_sha256", _add_content_sha256),
    _Migration(2, "artifact_publications.authors + external_ids", _add_publication_credits),
    _Migration(3, "artifact_pins", _add_pins),
    _Migration(4, "artifact_versions.blob_attempt", _add_blob_attempt),
    _Migration(5, "import_staging", _add_import_staging),
    _Migration(6, "artifact_versions.last_used_at + minted", _add_use_and_minted),
    _Migration(7, "artifact_versions.superseded_by", _add_superseded_by),
    _Migration(8, "artifact_publications.token hashed", _hash_publication_tokens),
    _Migration(9, "notebook_workers (now the consumer's)", _notebook_workers_moved),
    _Migration(10, "artifact_publications: one active per version", _one_active_publication),
    _Migration(11, "misbound embedded builds (now the consumer's repair)", _nothing),
    _Migration(12, "retention_roots + retention_edges; pins become roots", _add_retention),
    _Migration(13, "nodes + node_inputs; artifact_versions.definition_id", _add_graph),
    _Migration(
        14, "build_releases + references + authorities; release_id, computation_key", _add_releases
    ),
    _Migration(15, "node_links", _add_node_links),
    _Migration(
        16, "idx_node_links_target on (scope, target_node_id, relation)", _reorder_link_target_index
    ),
    _Migration(17, "retention_roots keyed by tenant", _key_roots_by_tenant),
    _Migration(18, "idx_versions_superseded_by", _index_pointers),
    _Migration(19, "idx_names_version, idx_aliases_version, idx_pending_version", _index_holds),
    _Migration(20, "idx_build_open replaces idx_build_computation", _index_open_builds),
    _Migration(21, "import_staging keyed by blob_token; state", _add_staging_tokens),
    _Migration(22, "artifact_high_water", _add_high_water),
    _Migration(23, "artifact_versions.blob_of; idx_versions_content", _add_blob_of),
]

RETENTION_SCHEMA_VERSION = 12
"""The first schema whose folders are kept by edges; a store upgraded from below it has
manifests whose requirements nobody has written yet."""

_LATEST_SCHEMA_VERSION = max((m.version for m in _MIGRATIONS), default=_BASELINE_SCHEMA_VERSION)


class StoreSchemaMismatch(RuntimeError):
    """The store's schema is not one this release can open as asked."""


def _newer_schema_error(current: int) -> StoreSchemaMismatch:
    return StoreSchemaMismatch(
        f"The artifact store's schema is version {current}, newer than this vestigo "
        f"supports ({_LATEST_SCHEMA_VERSION}). Upgrade the application, or restore a "
        "backup taken before the upgrade."
    )


# Postgres triggers install_guards puts on the ledger. They raise SQLSTATE 09000
# (triggered_action_exception), which no error the store catches covers. Each function
# searches the ledger's schema alone ({schema}, then pg_temp last), so a role's own
# schema or a temporary table cannot stand in for retention_roots. Where a finished
# version reads its bytes may move only as the store moves it: a share fills blob_of
# once, with a key holding the bytes it recorded, and a pointer whose canonical goes
# clears superseded_by for a copy of its own (blob_attempt). Its content_sha256,
# input_versions and definition_id may be filled where empty, as content_digest, an
# import and set_definitions do; last_used_at and ready or superseded move freely.
_GUARD_FUNCTIONS_SQL = """
CREATE OR REPLACE FUNCTION vestigo_guard_finished_version() RETURNS trigger
LANGUAGE plpgsql SET search_path = {schema}, pg_temp AS $guard$
BEGIN
    IF OLD.state IN ('ready', 'superseded') AND (
        NEW.state NOT IN ('ready', 'superseded')
        OR (NEW.state = 'ready' AND NEW.superseded_by IS NOT NULL)
        OR (NEW.id, NEW.version, NEW.tenant, NEW.provenance_hash, NEW.transform_spec,
            NEW.principal, NEW.schema_json, NEW.row_count, NEW.byte_size, NEW.created_at,
            NEW.minted, NEW.release_id, NEW.computation_key)
           IS DISTINCT FROM
           (OLD.id, OLD.version, OLD.tenant, OLD.provenance_hash, OLD.transform_spec,
            OLD.principal, OLD.schema_json, OLD.row_count, OLD.byte_size, OLD.created_at,
            OLD.minted, OLD.release_id, OLD.computation_key)
        OR (COALESCE(OLD.content_sha256, '') <> ''
            AND NEW.content_sha256 IS DISTINCT FROM OLD.content_sha256)
        OR (COALESCE(OLD.input_versions, '') <> ''
            AND NEW.input_versions IS DISTINCT FROM OLD.input_versions)
        OR (OLD.definition_id IS NOT NULL
            AND NEW.definition_id IS DISTINCT FROM OLD.definition_id)
        OR (NEW.blob_of IS DISTINCT FROM OLD.blob_of AND (OLD.blob_of IS NOT NULL
            OR COALESCE(OLD.content_sha256, '') = ''
            OR NOT EXISTS (
                -- What _equal_bytes would share: a holder of its tenant with the bytes
                -- this version recorded, under a key no attempt writes.
                SELECT 1 FROM artifact_versions av
                WHERE av.content_sha256 = OLD.content_sha256
                  AND av.byte_size = OLD.byte_size
                  AND COALESCE(av.tenant, '') = COALESCE(OLD.tenant, '')
                  AND av.state IN ('ready', 'superseded') AND av.minted = 0
                  AND av.superseded_by IS NULL
                  AND (av.blob_of IS NOT NULL OR av.blob_attempt IS NULL)
                  AND NOT (av.id = OLD.id AND av.version = OLD.version)
                  AND COALESCE(av.blob_of, av.id || '@v=' || av.version) = NEW.blob_of)))
        OR (NEW.superseded_by IS NOT NULL
            AND NEW.superseded_by IS DISTINCT FROM OLD.superseded_by)
        -- A pointer's canonical going: the pointer takes a copy under an attempt key.
        OR (OLD.superseded_by IS NOT NULL AND NEW.superseded_by IS NULL
            AND NEW.blob_attempt IS NULL)
        OR (NEW.blob_attempt IS DISTINCT FROM OLD.blob_attempt
            AND NOT (OLD.superseded_by IS NOT NULL AND NEW.superseded_by IS NULL))
    ) THEN
        RAISE EXCEPTION 'vestigo guard: %@v=% is %, so what it recorded and the bytes '
            'it reads stay as they are', OLD.id, OLD.version, OLD.state
            USING ERRCODE = 'triggered_action_exception';
    END IF;
    RETURN NEW;
END
$guard$;

CREATE OR REPLACE FUNCTION vestigo_guard_held_version() RETURNS trigger
LANGUAGE plpgsql SET search_path = {schema}, pg_temp AS $guard$
BEGIN
    IF EXISTS (SELECT 1 FROM retention_roots
               WHERE artifact_id = OLD.id AND version = OLD.version) THEN
        RAISE EXCEPTION 'vestigo guard: %@v=% is held by a retention root; '
            'release it first', OLD.id, OLD.version
            USING ERRCODE = 'triggered_action_exception';
    END IF;
    RETURN OLD;
END
$guard$;

CREATE OR REPLACE FUNCTION vestigo_guard_truncate() RETURNS trigger
LANGUAGE plpgsql SET search_path = {schema}, pg_temp AS $guard$
BEGIN
    RAISE EXCEPTION 'vestigo guard: % is not emptied in one go', TG_TABLE_NAME
        USING ERRCODE = 'triggered_action_exception';
END
$guard$;
"""

# (trigger and its function, table or None for every ledger table, event, ROW or
# STATEMENT). Made only where missing.
_GUARD_TRIGGERS: tuple[tuple[str, str | None, str, str], ...] = (
    ("vestigo_guard_finished_version", "artifact_versions", "UPDATE", "ROW"),
    ("vestigo_guard_held_version", "artifact_versions", "DELETE", "ROW"),
    ("vestigo_guard_truncate", None, "TRUNCATE", "STATEMENT"),
)


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


_SCHEMA_SQL = """
-- Artifact versions: immutable once state="ready"
CREATE TABLE IF NOT EXISTS artifact_versions (
    id TEXT NOT NULL,
    version INTEGER NOT NULL,
    state TEXT NOT NULL DEFAULT 'building',
    provenance_hash TEXT NOT NULL,
    schema_json TEXT,
    row_count INTEGER,
    byte_size INTEGER,
    created_at REAL NOT NULL,
    transform_spec TEXT,
    input_versions TEXT,  -- JSON: {"uri": "version_string", ...} for staleness detection
    tenant TEXT NOT NULL DEFAULT '',  -- Tenant ID ('' = tenantless, matches names/aliases/tags)
    principal TEXT,  -- Principal ID that created this artifact
    content_sha256 TEXT,  -- Digest of the stored bytes (see migration 1)
    blob_attempt TEXT,  -- Build attempt whose bytes this reads; NULL = shared key (migration 4)
    last_used_at REAL,  -- Last finalize, hit or read; NULL reads as created_at (migration 6)
    minted INTEGER NOT NULL DEFAULT 0,  -- 1 = the store made up the id (migration 6)
    superseded_by TEXT,  -- id@v=N whose blob this reads, having none of its own (migration 7)
    definition_id TEXT,  -- the structural node this version was produced by (migration 13)
    release_id TEXT,  -- the release that made this version current (migration 14)
    computation_key TEXT,  -- the bound computation's parent hash (migration 14)
    blob_of TEXT,  -- blob key (id@v=N) of equal bytes this reads; NULL = its own (migration 23)
    PRIMARY KEY (id, version)
);

-- The producing node, for "every version of this definition" (migration 13)
CREATE INDEX IF NOT EXISTS idx_versions_definition ON artifact_versions(definition_id);
-- A release's outputs, and every output of one bound computation (migration 14)
CREATE INDEX IF NOT EXISTS idx_versions_release ON artifact_versions(release_id);
CREATE INDEX IF NOT EXISTS idx_versions_computation ON artifact_versions(computation_key);

-- Index for provenance lookup (deduplication)
CREATE INDEX IF NOT EXISTS idx_provenance ON artifact_versions(provenance_hash);

-- Unique constraint for idempotent finalize: (tenant, provenance_hash) for ready artifacts.
-- Prevents duplicate ready artifacts for the same computation within a tenant. Relies on
-- tenant being '' (never NULL) for tenantless rows: SQLite treats NULLs as distinct, which
-- would let duplicate tenantless ready rows slip through (see _init_schema normalization).
CREATE UNIQUE INDEX IF NOT EXISTS idx_tenant_provenance_unique
ON artifact_versions(tenant, provenance_hash)
WHERE state = 'ready';

-- Index for state queries (e.g., cleanup of failed artifacts)
CREATE INDEX IF NOT EXISTS idx_state ON artifact_versions(state);

-- Index for tenant queries (multi-tenant isolation)
CREATE INDEX IF NOT EXISTS idx_versions_tenant ON artifact_versions(tenant);

-- Name pointers: mutable, point to artifact versions
-- In multi-tenant mode, (tenant, name) is the unique key
-- Note: tenant uses '' (empty string) instead of NULL for personal mode
-- because SQLite's PRIMARY KEY doesn't treat NULLs as equal
CREATE TABLE IF NOT EXISTS artifact_names (
    name TEXT NOT NULL,
    artifact_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    updated_at REAL NOT NULL,
    tenant TEXT NOT NULL DEFAULT '',  -- Tenant ID ('' for personal mode)
    PRIMARY KEY (tenant, name),
    FOREIGN KEY (artifact_id, version) REFERENCES artifact_versions(id, version)
);

-- Index for name lookup without tenant (personal mode)
CREATE INDEX IF NOT EXISTS idx_names_name ON artifact_names(name);
"""
_SCHEMA_SQL += ";\n".join(
    [_POINTER_INDEX_SQL, _SHARED_KEY_INDEX_SQL, _CONTENT_INDEX_SQL, _NAME_VERSION_INDEX_SQL, ""]
)

# Every table and index _SCHEMA_SQL makes, and the index on active publications. Looked
# for only in a store stamped current: in one behind, the newest are the migrations' to make.
_FIRST_BOOT_OBJECTS = frozenset(
    re.findall(r"CREATE (?:UNIQUE )?(?:TABLE|INDEX) IF NOT EXISTS (\w+)", _SCHEMA_SQL)
) | {"idx_publications_active"}

# The structural graph (ADR 002 §6): content-addressed nodes and their input ports,
# under an identity scope derived from the tenant. Written by the application with
# a version (definition_id) or on its own; never garbage collected here.
_SCHEMA_SQL += "\n" + ";\n".join(GRAPH_DDL) + ";\n"
# Releases (ADR 002 §7.2): a build's publication events, the references that follow
# them and the slots they win.
_SCHEMA_SQL += "\n" + ";\n".join(RELEASE_DDL) + ";\n"
# The highest version each id ever had deleted, so a number is never handed out twice:
# a requirer's edge, a descendant's lineage, a review and a blob key all name id@v=N.
_SCHEMA_SQL += _HIGH_WATER_DDL + ";\n"

# Registry tables (aliases / tags / audit). Run unconditionally at init; CREATE IF NOT EXISTS makes
# it idempotent for fresh and existing databases.
_REGISTRY_SCHEMA_SQL = """
-- Aliases: mutable intent pointers (champion, candidate, ...) on a name.
-- A name can hold many aliases; each points at one artifact version.
CREATE TABLE IF NOT EXISTS artifact_aliases (
    name TEXT NOT NULL,
    alias TEXT NOT NULL,
    artifact_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    updated_at REAL NOT NULL,
    tenant TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (tenant, name, alias)
);
CREATE INDEX IF NOT EXISTS idx_aliases_name ON artifact_aliases(name);

-- Version tags: facts about a specific artifact version (auc=0.91, ...).
CREATE TABLE IF NOT EXISTS artifact_tags (
    artifact_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    updated_at REAL NOT NULL,
    tenant TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (tenant, artifact_id, version, key)
);
CREATE INDEX IF NOT EXISTS idx_tags_artifact ON artifact_tags(artifact_id, version);

-- Append-only audit of every name/alias/tag mutation. Written in the
-- same transaction as the mutation; never updated or deleted.
CREATE TABLE IF NOT EXISTS registry_audit (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL NOT NULL,
    actor TEXT,
    action TEXT NOT NULL,
    name TEXT,
    alias TEXT,
    artifact_id TEXT,
    from_artifact_id TEXT,
    from_version INTEGER,
    to_version INTEGER,
    key TEXT,
    value TEXT,
    tenant TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_audit_name ON registry_audit(name);

-- Pending alias changes awaiting approval (one per alias). Created when a
-- protected alias is moved/deleted; an approve applies it, a reject
-- discards it. Both outcomes are audited.
CREATE TABLE IF NOT EXISTS registry_pending (
    name TEXT NOT NULL,
    alias TEXT NOT NULL,
    action TEXT NOT NULL,            -- 'set' or 'delete'
    artifact_id TEXT,                -- target for 'set'
    version INTEGER,
    requested_by TEXT,
    requested_at REAL NOT NULL,
    tenant TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (tenant, name, alias)
);
"""
# Beside their tables, so every path that makes the tables makes them; migration 19 for
# a ledger made before them.
_REGISTRY_SCHEMA_SQL += "".join(ddl + ";\n" for ddl in _REFERENCE_VERSION_INDEX_SQL)

# Publications: opt-in, per-artifact-version public read grants.
#
# A token is bound to one (artifact_id, version) for good. Revoking sets ``revoked_at`` and keeps
# the row, so a token can never be reused for different content: a URL printed in a paper must fail
# closed, never resolve to something else.
_PUBLICATION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS artifact_publications (
    token TEXT PRIMARY KEY,  -- SHA-256 hex of the link's token (migration 8), never the token
    artifact_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    tenant TEXT NOT NULL DEFAULT '',
    title TEXT,
    published_at REAL NOT NULL,
    published_by TEXT,
    content_sha256 TEXT,
    revoked_at REAL,
    authors TEXT,        -- JSON list of {name, orcid, affiliation} (migration 2)
    external_ids TEXT    -- JSON list of {scheme, value} (migration 2)
);
CREATE INDEX IF NOT EXISTS idx_publications_artifact
ON artifact_publications(artifact_id, version);
CREATE INDEX IF NOT EXISTS idx_publications_tenant ON artifact_publications(tenant);

-- Why a version is kept, for a reason the store has no other way to know: a
-- pin (kind 'pin', the holder its reason) is a snapshot a platform must be
-- able to restore, a review still open. A root for garbage collection, as a
-- name or a publication is. One row per tenant and holder, so two release
-- independently (keyed by tenant from migration 17).
CREATE TABLE IF NOT EXISTS retention_roots (
    tenant TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL,
    holder TEXT NOT NULL,
    artifact_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    created_at REAL NOT NULL,
    created_by TEXT,
    PRIMARY KEY (tenant, kind, holder, artifact_id, version)
);
CREATE INDEX IF NOT EXISTS idx_retention_roots_version
ON retention_roots(artifact_id, version);
CREATE INDEX IF NOT EXISTS idx_retention_roots_tenant
ON retention_roots(tenant);

-- What a version needs beside its lineage: a folder manifest requires the file
-- versions it names, a checkpoint its components. Kept while the requirer is,
-- and evicted with it. Declared by the writer as data; the store reads no
-- blob to learn them.
CREATE TABLE IF NOT EXISTS retention_edges (
    tenant TEXT NOT NULL DEFAULT '',
    from_artifact_id TEXT NOT NULL,
    from_version INTEGER NOT NULL,
    to_artifact_id TEXT NOT NULL,
    to_version INTEGER NOT NULL,
    PRIMARY KEY (from_artifact_id, from_version, to_artifact_id, to_version)
);
CREATE INDEX IF NOT EXISTS idx_retention_edges_to
ON retention_edges(to_artifact_id, to_version);

-- The consumer's part of a schema upgrade, done once per database: a step the
-- store cannot do itself (it reads no blob) is recorded here when complete, so
-- a crash between the migration and the step redoes the step, not skips it.
CREATE TABLE IF NOT EXISTS store_upgrades (
    name TEXT PRIMARY KEY,
    applied_at REAL NOT NULL
);

-- Bytes uploaded ahead of the import that names them (PUT
-- /v1/artifacts/import/blobs/{sha256}). Per tenant: a digest is no proof of
-- holding the bytes, since a publication's page prints it, so one tenant's
-- upload must never satisfy another's import. The BlobStore interface lists
-- no keys, so this is also how an upload that is never imported is found again,
-- its row written before its bytes.
"""
_PUBLICATION_SCHEMA_SQL += _IMPORT_STAGING_DDL + ";\n"

# Bound on the retry of finalize_canonical_together and finalize_and_set_name. A
# conflict means a competing writer committed a ready row with our provenance; one
# retry supersedes it and wins. More than two rounds means sustained contention on
# a single provenance, where failing loudly beats spinning.
_CANONICAL_PROMOTE_ATTEMPTS = 3


class AllTenants(Enum):
    """The tenant of the whole-store reads (``read_audit``, ``read_events``,
    ``find_dependents``, ``list_name_reads``) by default: no tenant filter at all, for
    the CLI and admin views; distinct from ``None``, the ``''`` default tenant."""

    ALL = "all"


ALL_TENANTS = AllTenants.ALL


class ArtifactStore:
    """Artifact metadata (SQLite or Postgres) over a pluggable blob store.

    Thread-safe: one connection per operation (WAL on SQLite). Lifecycle:
    ``create_artifact`` (building), write the blob, ``finalize_artifact`` (ready,
    or the existing row on a provenance duplicate).
    """

    def __init__(
        self,
        artifact_dir: Path,
        blob_store: BlobStore | None = None,
        dialect: SqlDialect | None = None,
        *,
        read_only: bool = False,
    ):
        """Open or create the store under ``artifact_dir``.

        ``blob_store`` defaults to a ``LocalBlobStore`` in ``{artifact_dir}/blobs``;
        ``dialect`` defaults to SQLite under ``artifact_dir``. With a shared
        ``PostgresDialect`` the blob store should be remote too, or the store is only
        coherent on one machine.

        ``read_only`` is for commands that only inspect a store: it never creates or
        migrates the schema, creates no file or directory, and refuses a store that is
        not at this release's version.

        Raises:
            StoreSchemaMismatch: the schema is newer than this release, or, with
                ``read_only``, older or missing, or its local blob directory missing.
        """
        from vestigo.file_modes import narrow, private_dir, private_file

        self.artifact_dir = artifact_dir
        self.db_path = artifact_dir / "artifacts.sqlite"
        # Before anything is created: an inspect command pointed at a wrong path must
        # not leave a new store behind. The default blob store creates its directory.
        if read_only and (
            (dialect is None and not self.db_path.is_file())
            or (blob_store is None and not (artifact_dir / "blobs").is_dir())
        ):
            raise StoreSchemaMismatch(
                f"No artifact store at {artifact_dir}. This command only reads, so it does "
                "not create one."
            )
        if not read_only:
            # Every tenant's metadata, names and blobs: no other account on the host reads them.
            private_dir(artifact_dir)

        if blob_store is None:
            from vestigo.blob_store import LocalBlobStore

            self.blobs_dir = artifact_dir / "blobs"
            self.blob_store: BlobStore = LocalBlobStore(self.blobs_dir)
        else:
            self.blob_store = blob_store
            # Back-compat attribute, set for the local store only.
            from vestigo.blob_store import LocalBlobStore

            if isinstance(blob_store, LocalBlobStore):
                self.blobs_dir = blob_store.blobs_dir
            else:
                self.blobs_dir = artifact_dir / "blobs"  # May not exist for remote stores
                if blob_store.staging_dir is None:
                    # A streamed write lands here whole before upload; garbage_collect sweeps it.
                    blob_store.staging_dir = artifact_dir / "staging"

        if dialect is None:
            private_file(self.db_path)
            for journal in ("-wal", "-shm"):
                sibling = self.db_path.with_name(self.db_path.name + journal)
                try:
                    narrow(sibling, 0o600)
                except FileNotFoundError:
                    # Absent, or deleted under us as the last open connection elsewhere closed.
                    continue

        # Every query goes through _get_connection, so the dialect is the one place a second backend
        # has to be taught about; see sql_backend.py for what differs.
        self._dialect: SqlDialect = dialect if dialect is not None else SqliteDialect(self.db_path)
        if read_only:
            self._require_current_schema()
        else:
            self._init_schema()

    def _get_connection(self) -> StoreConnection:
        """Open a connection configured by the active dialect (see ``SqliteDialect.connect``)."""
        return self._dialect.connect()

    @property
    def dialect(self) -> SqlDialect:
        """The metadata backend this store is using.

        Public so the build store can share the database and its connection pool.
        """
        return self._dialect

    def close(self) -> None:
        """Release backend resources. Idempotent.

        Needed for Postgres, whose pool runs worker threads that outlive the store. On
        SQLite it closes the connections kept open between calls, which otherwise close
        when the store is collected: close first to delete or copy the database file.
        """
        self._dialect.close()

    def ping(self) -> None:
        """Run a trivial query; raises when the metadata database is unreachable."""
        conn = self._get_connection()
        try:
            conn.execute("SELECT 1").fetchone()
        finally:
            conn.close()

    def _names_need_tenant(self, conn: StoreConnection) -> bool:
        """A legacy ``artifact_names`` without its ``tenant`` key column."""
        return self._dialect.schema_exists(
            conn, "artifact_names"
        ) and not self._dialect.column_exists(conn, "artifact_names", "tenant")

    def _init_schema(self) -> None:
        """Create the schema, or migrate an existing database to the latest version."""
        conn = self._get_connection()
        try:
            # The migration below upgrades databases from older versions in SQLite's own
            # vocabulary (sqlite_master, PRAGMA, rowid). A newer backend has no such history and
            # goes straight to the current schema.
            if not self._dialect.supports_legacy_migration:
                # Fast path: a store is constructed per session in several places and the lock below
                # is global, so take it only while the schema is missing.
                if self._dialect.schema_exists(conn):
                    # Existing database: it may still be behind.
                    self._apply_schema_migrations(conn)
                    return

                # CREATE TABLE IF NOT EXISTS is not concurrency-safe in Postgres: simultaneous
                # creators race in the system catalog and all but one fail on
                # pg_type_typname_nsp_index, which is exactly a multi-node first boot. Both scripts
                # share one transaction so the lock covers them.
                self._dialect.begin_write(conn, _SCHEMA_KEY)
                self._dialect.execute_ddl(conn, _SCHEMA_SQL)
                self._dialect.execute_ddl(conn, _REGISTRY_SCHEMA_SQL)
                self._dialect.execute_ddl(conn, _PUBLICATION_SCHEMA_SQL)
                conn.execute(_ACTIVE_PUBLICATION_INDEX_SQL)
                # Created from the constants, which are the latest shape, so it
                # is already current and must not replay migrations that would
                # add what it was born with.
                self._dialect.execute_ddl(conn, _SCHEMA_VERSION_SQL)
                self._stamp_schema_version(conn, _LATEST_SCHEMA_VERSION)
                conn.commit()
                return

            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='artifact_versions'"
            )
            table_exists = cursor.fetchone() is not None

            if table_exists:
                cursor = conn.execute("PRAGMA table_info(artifact_versions)")
                columns = {row["name"] for row in cursor.fetchall()}

                if "tenant" not in columns:
                    self._dialect.begin_write(conn, _SCHEMA_KEY)
                    # Looked at again under the lock: another process may have added it.
                    if not self._dialect.column_exists(conn, "artifact_versions", "tenant"):
                        conn.execute("ALTER TABLE artifact_versions ADD COLUMN tenant TEXT")
                        conn.execute("ALTER TABLE artifact_versions ADD COLUMN principal TEXT")
                        conn.execute(
                            "CREATE INDEX IF NOT EXISTS idx_versions_tenant "
                            "ON artifact_versions(tenant)"
                        )
                    conn.commit()

                # Normalize tenant storage and (re)build the uniqueness index. Tenantless rows must
                # be '' (not NULL): SQLite treats NULLs as distinct, so the (tenant,
                # provenance_hash) uniqueness would not hold. Drop the index, normalize NULL -> '',
                # collapse duplicate ready rows, rebuild. Idempotent: skips once no NULL tenants
                # remain and the index exists. One write transaction for the check and the
                # rebuild: DROP INDEX alone would commit by itself, so a failure part way left no
                # index, and two processes upgrading together could interleave.
                self._dialect.begin_write(conn, _SCHEMA_KEY)
                has_null_tenant = (
                    conn.execute(
                        "SELECT 1 FROM artifact_versions WHERE tenant IS NULL LIMIT 1"
                    ).fetchone()
                    is not None
                )
                index_exists = (
                    conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='index' "
                        "AND name='idx_tenant_provenance_unique'"
                    ).fetchone()
                    is not None
                )
                if has_null_tenant or not index_exists:
                    conn.execute("DROP INDEX IF EXISTS idx_tenant_provenance_unique")
                    conn.execute("UPDATE artifact_versions SET tenant = '' WHERE tenant IS NULL")
                    # Keep the newest ready row per (tenant, provenance_hash) and supersede the rest
                    # so the unique index can be built. Superseded rows stay fetchable by explicit
                    # id+version.
                    conn.execute(
                        """
                        UPDATE artifact_versions SET state = 'superseded'
                        WHERE state = 'ready' AND rowid NOT IN (
                            SELECT MAX(rowid) FROM artifact_versions
                            WHERE state = 'ready'
                            GROUP BY tenant, provenance_hash
                        )
                        """
                    )
                    conn.execute(
                        """
                        CREATE UNIQUE INDEX IF NOT EXISTS idx_tenant_provenance_unique
                        ON artifact_versions(tenant, provenance_hash)
                        WHERE state = 'ready'
                        """
                    )
                conn.commit()

                # A database without the table has no names to rebuild.
                if self._names_need_tenant(conn):
                    self._dialect.begin_write(conn, _SCHEMA_KEY)
                    # Looked at again under the lock: another process may have rebuilt it.
                    if self._names_need_tenant(conn):
                        # Recreate the table: SQLite cannot change a primary key.
                        conn.execute("ALTER TABLE artifact_names RENAME TO artifact_names_old")
                        conn.execute("""
                            CREATE TABLE artifact_names (
                                name TEXT NOT NULL,
                                artifact_id TEXT NOT NULL,
                                version INTEGER NOT NULL,
                                updated_at REAL NOT NULL,
                                tenant TEXT NOT NULL DEFAULT '',
                                PRIMARY KEY (tenant, name),
                                FOREIGN KEY (artifact_id, version)
                                    REFERENCES artifact_versions(id, version)
                            )
                        """)
                        # '' tenant (personal mode), not NULL, so the unique constraint holds.
                        conn.execute("""
                            INSERT INTO artifact_names
                                (name, artifact_id, version, updated_at, tenant)
                            SELECT name, artifact_id, version, updated_at, ''
                            FROM artifact_names_old
                        """)
                        conn.execute("DROP TABLE artifact_names_old")
                        conn.execute(
                            "CREATE INDEX IF NOT EXISTS idx_names_name ON artifact_names(name)"
                        )
                    conn.commit()
            else:
                # Born at the latest shape, so it must not replay migrations that would
                # add what the constants already gave it. Every table and the stamp in one
                # transaction, as on Postgres: another process that found the tables
                # without the stamp would take the store for the baseline, and a boot
                # that died part way would leave a store stamped current without what
                # the rest adds (migration 10's index, which an existing store gets from
                # the migration, after revoking duplicate active rows).
                self._dialect.begin_write(conn, _SCHEMA_KEY)
                self._dialect.execute_ddl(
                    conn,
                    _SCHEMA_SQL
                    + _REGISTRY_SCHEMA_SQL
                    + _PUBLICATION_SCHEMA_SQL
                    + _ACTIVE_PUBLICATION_INDEX_SQL
                    + ";"
                    + _SCHEMA_VERSION_SQL,
                )
                self._stamp_schema_version(conn, _LATEST_SCHEMA_VERSION)
                conn.commit()

            if table_exists:
                # Registry and publication tables, for a database from before them.
                self._dialect.begin_write(conn, _SCHEMA_KEY)
                self._dialect.execute_ddl(conn, _REGISTRY_SCHEMA_SQL + _PUBLICATION_SCHEMA_SQL)
                if not self._dialect.column_exists(conn, "registry_audit", "from_artifact_id"):
                    conn.execute("ALTER TABLE registry_audit ADD COLUMN from_artifact_id TEXT")
                conn.commit()

            # After the SQLite-only steps above brought a legacy database to the baseline.
            # Everything from here is portable.
            self._apply_schema_migrations(conn)

            # SQLite again. A v0.4.0 first boot ran its scripts one at a time and stamped
            # the store current between them, so one killed part way lacks what came
            # after, which no migration makes.
            if table_exists and _first_boot_missing(conn):
                self._dialect.begin_write(conn, _SCHEMA_KEY)
                if _first_boot_missing(conn):  # Looked at again under the lock.
                    self._dialect.execute_ddl(conn, _SCHEMA_SQL)
                    _one_active_publication(conn, self._dialect)
                conn.commit()
        finally:
            conn.close()

    # --- Artifact CRUD ---

    def create_artifact(
        self,
        artifact_id: str,
        provenance_hash: str,
        transform_spec: TransformSpec | None = None,
        input_versions: dict[str, str] | None = None,
        tenant: str | None = None,
        principal: str | None = None,
        minted: bool = False,
        requires: Collection[tuple[str, int]] = (),
        definition: Sequence[NodeSpec] = (),
        release_id: str | None = None,
        computation_key: str | None = None,
    ) -> int:
        """Create a new artifact version in "building" state and return its number.

        Versions are numbered per id past every version it has had, deleted ones too,
        so a number is never handed out twice. ``input_versions`` maps input
        URI to version for staleness checks. ``minted`` means the caller made the id up
        (``uuid4``) for this computation, so retention may collect its latest version;
        later versions of a minted id stay minted. ``requires`` names the versions this
        one needs beside its inputs (a folder's files): retention keeps them while it is
        kept and evicts them with it. ``definition`` is the structure that produced it
        (ADR 002 §6.3): nodes written to :attr:`graph` on this transaction, the last of
        them recorded as the version's ``definition_id``. ``release_id`` names the
        release that will make it current (:mod:`vestigo.releases`); ``computation_key``
        the bound computation it belongs to, the parent its provenance hash derives from
        (§7.1), so every output of one computation can be found whatever its labels.

        Raises:
            ArtifactIdTaken: If a version of ``artifact_id`` belongs to another tenant.
            ValueError: If ``artifact_id`` is empty, holds ``@v=``, ``/`` or ``\\``, is
                ``..``, or ends as an attempt's blob id does (:func:`reject_unsafe_artifact_id`);
                or ``release_id`` names no release, one already settled, or one of
                another tenant.
        """
        reject_unsafe_artifact_id(artifact_id)
        conn = self._get_connection()
        try:
            self._hold_off_sweeps(conn)
            version, was_minted = self._next_version(conn, artifact_id, tenant)
            if release_id is not None:
                self._stage_under(conn, release_id, tenant, final=False)

            input_versions_json = json.dumps(input_versions) if input_versions else None
            definition_id = (
                self.graph.put_batch_on(conn, definition, tenant=tenant)[-1] if definition else None
            )

            conn.execute(
                """
                INSERT INTO artifact_versions
                    (id, version, state, provenance_hash, created_at,
                     transform_spec, input_versions, tenant, principal, minted,
                     definition_id, release_id, computation_key)
                VALUES (?, ?, 'building', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    artifact_id,
                    version,
                    provenance_hash,
                    time.time(),
                    transform_spec.canonical_json if transform_spec else None,
                    input_versions_json,
                    # Tenantless rows store '' (never NULL) so the uniqueness index treats them as
                    # equal, as names/aliases/tags do.
                    tenant if tenant is not None else "",
                    principal,
                    1 if minted or was_minted else 0,
                    definition_id,
                    release_id,
                    computation_key,
                ),
            )
            self._write_requirements(conn, artifact_id, version, tenant, requires)
            conn.commit()
            return version
        finally:
            conn.close()

    def _stage_under(
        self, conn: StoreConnection, release_id: str, tenant: str | None, *, final: bool
    ) -> None:
        """Hold *release_id*'s build key shared and refuse a settled release, on the
        transaction that writes a row staged under it.

        An acceptance holds the key exclusively from its read of the release's rows to
        its commit, so the row lands before that read, where it counts, or after the
        commit, where the release reads as settled here. Stagers do not queue on each
        other. Taken after the id's key: a build id that is also an artifact id is then
        held already, and the shared lock is no upgrade to wait for. On SQLite the write
        lock already serializes them all.

        Raises:
            ValueError: *release_id* names no release, one accepted, rejected or
                abandoned, one of another tenant than *tenant*, or with *final* one that
                is not a ``final``.
        """
        row = conn.execute(
            "SELECT build_id FROM build_releases WHERE release_id = ?", (release_id,)
        ).fetchone()
        if row is None:
            conn.rollback()
            if final:
                raise ValueError(f"release {release_id} is not an unsettled final release")
            raise ValueError(f"release {release_id} does not exist")
        self._dialect.share_write(conn, row["build_id"])
        row = one(
            conn.execute(
                "SELECT kind, state, tenant FROM build_releases WHERE release_id = ?",
                (release_id,),
            )
        )
        if (row["tenant"] or "") != (tenant or ""):
            conn.rollback()
            raise ValueError(f"release {release_id} is another tenant's")
        if row["state"] in ("preparing", "prepared") and (not final or row["kind"] == "final"):
            return
        conn.rollback()
        if final:
            raise ValueError(f"release {release_id} is not an unsettled final release")
        raise ValueError(f"release {release_id} is {row['state']}")

    def _next_version(
        self, conn: StoreConnection, artifact_id: str, tenant: str | None
    ) -> tuple[int, int]:
        """The id's next version number, and whether any version of it was minted, on a
        transaction opened here that serializes writers to the id.

        Raises:
            ArtifactIdTaken: a version of the id belongs to another tenant.
        """
        # So the MAX(version)+1 read can't race a concurrent create for the same id into a
        # primary-key collision. The key names what is contended so a backend can lock
        # narrowly; SQLite ignores it and locks the file.
        self._dialect.begin_write(conn, artifact_id)
        if self._held_by_another_tenant(conn, artifact_id, tenant):
            conn.rollback()
            raise ArtifactIdTaken(f"{artifact_id} already exists under another tenant")
        row = one(
            conn.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 AS next_version, "
                "COALESCE(MAX(minted), 0) AS was_minted "
                "FROM artifact_versions WHERE id = ?",
                (artifact_id,),
            )
        )
        # A delete writes the high water with the row it takes, so this read and the one
        # above see one or the other.
        deleted = conn.execute(
            "SELECT version FROM artifact_high_water WHERE id = ?", (artifact_id,)
        ).fetchone()
        floor = int(deleted["version"]) + 1 if deleted is not None else 1
        # By name: a Postgres row unpacks to its column names, not values.
        return max(int(row["next_version"]), floor), row["was_minted"]

    @staticmethod
    def _write_requirements(
        conn: StoreConnection,
        artifact_id: str,
        version: int,
        tenant: str | None,
        requires: Collection[tuple[str, int]],
    ) -> None:
        """Record what a version needs, on the transaction that writes its row."""
        for to_id, to_version in sorted(set(requires)):
            if (to_id, to_version) == (artifact_id, version):
                continue
            conn.execute(
                "INSERT INTO retention_edges "
                "(tenant, from_artifact_id, from_version, to_artifact_id, to_version) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT (from_artifact_id, from_version, to_artifact_id, to_version) "
                "DO NOTHING",
                (tenant if tenant is not None else "", artifact_id, version, to_id, to_version),
            )

    @cached_property
    def graph(self) -> GraphStore:
        """The structural graph this ledger holds (ADR 002 §6)."""
        return GraphStore(self._get_connection)

    def definition_of(
        self, artifact_id: str, version: int, *, tenant: str | None = None
    ) -> NodeId | None:
        """The node that produced a version, or ``None`` when none is recorded.

        Only a version of *tenant*: its node lives in that tenant's scope, where an
        edge from another scope could not reach it.
        """
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT definition_id FROM artifact_versions "
                "WHERE id = ? AND version = ? AND tenant = ?",
                (artifact_id, version, tenant if tenant is not None else ""),
            ).fetchone()
        finally:
            conn.close()
        return None if row is None else row["definition_id"]

    def set_definitions(
        self, definitions: Mapping[tuple[str, int], NodeId], *, tenant: str | None = None
    ) -> int:
        """Record the producing node of *tenant*'s versions that have none, in one transaction.

        For rows written before their writer recorded nodes; a version already
        attributed to a node keeps it, and a version of another tenant or missing is
        left alone. Returns how many versions it recorded a node for, so a caller can
        tell those apart from the pairs it skipped. Every node must be stored in
        *tenant*'s scope, where :meth:`definition_of` will look for it.

        Raises:
            ValueError: If a node is not a node id, or not stored in *tenant*'s scope;
                nothing is written then.
        """
        scope = identity_scope(tenant).hex()
        conn = self._get_connection()
        try:
            # It locks version rows a sweep's claim locks: the sweep's key first, and the
            # rows in one order, never the caller's.
            self._hold_off_sweeps(conn)
            for node in set(definitions.values()):
                stored = conn.execute(
                    "SELECT 1 FROM nodes WHERE scope = ? AND node_id = ?",
                    (scope, _checked_id(node)),
                ).fetchone()
                if stored is None:
                    raise ValueError(f"node {node} is not in the store for this tenant")
            recorded = 0
            for (artifact_id, version), node in sorted(definitions.items()):
                recorded += conn.execute(
                    "UPDATE artifact_versions SET definition_id = ? "
                    "WHERE id = ? AND version = ? AND tenant = ? AND definition_id IS NULL",
                    (node, artifact_id, version, tenant if tenant is not None else ""),
                ).rowcount
            conn.commit()
        finally:
            conn.close()
        return recorded

    def versions_lacking_definition(self, executor: str | None = None) -> list[ArtifactVersion]:
        """Current versions with a transform spec and no producing node, oldest first.

        Every tenant's versions: this is the read of a store-wide upgrade, and each
        version carries its ``tenant`` for the :meth:`set_definitions` call that
        records its node, one call per tenant. With *executor*, only the versions
        of that executor, selected in SQL by the prefix every stored spec starts
        with (``canonical_json`` sorts its keys). Oldest first is dependency order
        for rows one store wrote: a version's inputs were stored before it.
        """
        conn = self._get_connection()
        try:
            sql = f"""
                SELECT {_VERSION_COLUMNS}
                FROM artifact_versions
                WHERE definition_id IS NULL AND transform_spec IS NOT NULL
                  AND state IN ('ready', 'superseded')
            """
            params: tuple[str, ...] = ()
            if executor is not None:
                prefix = json.dumps({"executor": executor})[:-1] + ","
                sql += f" AND {_starts_with('transform_spec')}"
                params = (prefix, prefix)
            rows = conn.execute(sql + " ORDER BY created_at, id, version", params).fetchall()
        finally:
            conn.close()
        return [_version_from_row(row) for row in rows]

    def require(
        self, artifact_id: str, version: int, requires: Collection[tuple[str, int]]
    ) -> None:
        """Declare what a stored version requires, after the fact; idempotent.

        For versions written before their writer declared requirements. A new version
        declares them on ``create_artifact`` or ``import_artifact``, with its row.

        Raises:
            ValueError: If the version does not exist.
        """
        self.require_many({(artifact_id, version): requires})

    def require_many(
        self, requirements: Mapping[tuple[str, int], Collection[tuple[str, int]]]
    ) -> None:
        """Declare what each of several stored versions requires, in one transaction.

        Raises:
            ValueError: If any version does not exist; nothing is written then.
        """
        conn = self._get_connection()
        try:
            self._hold_off_sweeps(conn)
            # Each requirer locked, in key order: a delete or a sweep that went first left
            # no row, and one that comes after sees the edges. Unlocked, an edge from a
            # requirer deleted meanwhile held its target for good.
            for index, ((artifact_id, version), requires) in enumerate(
                sorted(requirements.items())
            ):
                row = self._lock_target(conn, artifact_id, version, "tenant", locked=index > 0)
                if row is None:
                    raise ValueError(f"Artifact {artifact_id}@v={version} not found")
                self._write_requirements(conn, artifact_id, version, row["tenant"], requires)
            conn.commit()
        finally:
            conn.close()

    def upgrade_applied(self, name: str) -> bool:
        """Whether the consumer's upgrade step *name* has run on this database."""
        conn = self._get_connection()
        try:
            row = conn.execute("SELECT 1 FROM store_upgrades WHERE name = ?", (name,)).fetchone()
        finally:
            conn.close()
        return row is not None

    def mark_upgrade_applied(self, name: str) -> None:
        """Record that the consumer's upgrade step *name* has run; idempotent."""
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT INTO store_upgrades (name, applied_at) VALUES (?, ?) "
                "ON CONFLICT (name) DO NOTHING",
                (name, time.time()),
            )
            conn.commit()
        finally:
            conn.close()

    def versions_declaring(self, content_type: str) -> list[ArtifactVersion]:
        """Every current (ready or superseded) version whose spec declares *content_type*."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                f"""
                SELECT {_VERSION_COLUMNS}
                FROM artifact_versions
                WHERE transform_spec LIKE ? ESCAPE '\\'
                  AND state IN ('ready', 'superseded')
                ORDER BY id, version
                """,
                (f"%{_like_literal(content_type)}%",),
            ).fetchall()
        finally:
            conn.close()
        return [
            version
            for version in (_version_from_row(row) for row in rows)
            if _declared_content_type(version.transform_spec) == content_type
        ]

    @staticmethod
    def _held_by_another_tenant(
        conn: StoreConnection, artifact_id: str, tenant: str | None
    ) -> bool:
        """Whether a version of ``artifact_id``, ``building`` included, belongs to another tenant.

        Run on the caller's write transaction, so no version can appear before its insert.
        """
        row = conn.execute(
            "SELECT 1 FROM artifact_versions WHERE id = ? AND COALESCE(tenant, '') <> ? LIMIT 1",
            (artifact_id, tenant or ""),
        ).fetchone()
        return row is not None

    @staticmethod
    def _ready_with_provenance(
        conn: StoreConnection, record: ArtifactVersion
    ) -> tuple[str, int] | None:
        """The ready row this record's computation already occupies, if any.

        Scoped exactly as ``idx_tenant_provenance_unique`` (ready only, per tenant,
        ``''`` and NULL the same), and run on the caller's write transaction so no row
        can appear between the check and the insert.
        """
        if record.state != "ready":
            # The index covers ready rows only, so nothing else can collide.
            return None

        tenant = record.tenant if record.tenant is not None else ""
        if tenant:
            row = conn.execute(
                "SELECT id, version FROM artifact_versions "
                "WHERE provenance_hash = ? AND state = 'ready' AND tenant = ?",
                (record.provenance_hash, tenant),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT id, version FROM artifact_versions "
                "WHERE provenance_hash = ? AND state = 'ready' "
                "AND (tenant = '' OR tenant IS NULL)",
                (record.provenance_hash,),
            ).fetchone()
        return (row["id"], row["version"]) if row is not None else None

    def _import_no_op(
        self, conn: StoreConnection, record: ArtifactVersion
    ) -> ImportedArtifact | None:
        """Where this record already lives here, else ``None``.

        Either the exact ``id@v=N`` or the same computation under another id; both
        mean nothing is written. A ``failed`` row at the exact key holds no result, so
        a result arriving for it is not a no-op: ``None``, and the caller fills the row
        in. An id another tenant holds is a conflict, at any version.

        Raises:
            ArtifactImportConflict: the id is another tenant's, or the exact key holds
                a different computation.
            ArtifactImportInProgress: the exact key is ``building`` here.
        """
        if self._held_by_another_tenant(conn, record.id, record.tenant):
            raise ArtifactImportConflict(f"{record.id} is already here, under another tenant.")
        existing = conn.execute(
            "SELECT provenance_hash, state FROM artifact_versions WHERE id = ? AND version = ?",
            (record.id, record.version),
        ).fetchone()
        if existing is not None:
            # Same id *and* same computation is the repeated import this is
            # for. A different computation under that id is two artifacts
            # claiming one name, and the caller has to be told: it is about to
            # name, tag and build on what it believes it just sent.
            if (existing["provenance_hash"] or "") != record.provenance_hash:
                raise ArtifactImportConflict(
                    f"{record.id}@v={record.version} is already here, holding a "
                    f"different computation. Import it under a fresh id."
                )
            if existing["state"] == "building":
                raise ArtifactImportInProgress(
                    f"{record.id}@v={record.version} is being built here; retry the "
                    "import once the build settles."
                )
            if existing["state"] != "failed" or record.state not in _RESULT_STATES:
                return ImportedArtifact(record.id, record.version, written=False)

        duplicate = self._ready_with_provenance(conn, record)
        if duplicate is not None:
            return ImportedArtifact(duplicate[0], duplicate[1], written=False)
        return None

    def _require_current_schema(self) -> None:
        """Refuse a store this release would migrate, without touching it."""
        conn = self._get_connection()
        try:
            current = None
            if self._dialect.schema_exists(conn, "schema_version"):
                row = conn.execute("SELECT MAX(version) AS version FROM schema_version").fetchone()
                current = row["version"] if row is not None else None
            missing = (
                _first_boot_missing(conn)
                if current == _LATEST_SCHEMA_VERSION and self._dialect.supports_legacy_migration
                else frozenset()
            )
        finally:
            conn.close()
        if current is not None and current > _LATEST_SCHEMA_VERSION:
            raise _newer_schema_error(current)
        if missing:
            raise StoreSchemaMismatch(
                f"The artifact store lacks {', '.join(sorted(missing))}, which a first boot "
                "killed part way leaves out. This command only reads, so it does not repair "
                "it. Back the store up, then open it once with a writer of this version."
            )
        if current is None or current < _LATEST_SCHEMA_VERSION:
            raise StoreSchemaMismatch(
                f"The artifact store's schema is version {current or _BASELINE_SCHEMA_VERSION}, "
                f"older than this vestigo ({_LATEST_SCHEMA_VERSION}). This command only reads, "
                "so it does not migrate it. Back the store up, then open it once with a "
                "writer of this version; or inspect it with the version that wrote it."
            )

    def _apply_schema_migrations(self, conn: StoreConnection) -> None:
        """Bring one database up to ``_LATEST_SCHEMA_VERSION``; a cheap no-op once current.

        Under the write lock the creation path takes, from the version read to the
        commit: two processes opening a database together would otherwise both apply
        migration N, and the loser of a non-idempotent one would fail.
        """
        self._dialect.begin_write(conn, _SCHEMA_KEY)
        self._dialect.execute_ddl(conn, _SCHEMA_VERSION_SQL)
        row = conn.execute("SELECT MAX(version) AS version FROM schema_version").fetchone()
        current = row["version"] if row is not None and row["version"] is not None else None

        if current is None:
            # A database that predates this table is at the baseline by definition: stamp it and let
            # the migrations below carry it forward.
            current = _BASELINE_SCHEMA_VERSION
            self._stamp_schema_version(conn, current)
        elif current > _LATEST_SCHEMA_VERSION:
            # A newer vestigo migrated this store; this one would write rows it does not
            # expect.
            raise _newer_schema_error(current)

        for migration in _MIGRATIONS:
            if migration.version <= current:
                continue
            logger.info(
                "Applying schema migration %d (%s)", migration.version, migration.description
            )
            migration.apply(conn, self._dialect)
            self._stamp_schema_version(conn, migration.version)
        conn.commit()

    def _stamp_schema_version(self, conn: StoreConnection, version: int) -> None:
        """Record a schema version, at most once (the caller holds the migration lock)."""
        existing = conn.execute(
            "SELECT 1 FROM schema_version WHERE version = ?", (version,)
        ).fetchone()
        if existing is not None:
            return
        conn.execute(
            "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
            (version, time.time()),
        )

    def _complete_imported(
        self,
        landed: ImportedArtifact,
        record: ArtifactVersion,
        blob: bytes | Path | None,
    ) -> None:
        """Fill in what an earlier, less complete write of this row left out.

        Import idempotency is by completeness, not existence. Bytes are rewritten in
        case a backend lost them. Empty lineage is filled in, because the team cache
        writes by provenance with ``inputs=[]`` and usually lands before a promotion
        that knows the inputs. Bytes, id, version and provenance hash never change.
        """
        if blob is not None and not self.blob_exists(landed.id, landed.version):
            # Under a key other versions may read too (blob_of): only the bytes it records.
            # A row with no digest ('' or NULL) shares no key, so any bytes repair it.
            recorded = self.get_artifact(landed.id, landed.version)
            if (
                recorded is None
                or not recorded.content_sha256
                or recorded.content_sha256 == _digest_of(blob)
            ):
                self._write_imported_blob(*self._blob_key(landed.id, landed.version), blob)
            else:
                logger.warning(
                    "%s@v=%d has no bytes, and the import's differ from its digest",
                    landed.id,
                    landed.version,
                )

        if not record.input_versions:
            return

        conn = self._get_connection()
        try:
            # Lineage is a hold on the inputs, as a name is.
            self._hold_off_sweeps(conn)
            self._dialect.begin_write(conn, landed.id)
            row = conn.execute(
                "SELECT input_versions FROM artifact_versions WHERE id = ? AND version = ?",
                (landed.id, landed.version),
            ).fetchone()
            # Only ever fills an absent value. A row that already names its
            # inputs is left exactly as it is, so an import can add history and
            # never rewrite it.
            if row is not None and not row["input_versions"]:
                conn.execute(
                    "UPDATE artifact_versions SET input_versions = ? WHERE id = ? AND version = ?",
                    (record.input_versions, landed.id, landed.version),
                )
            conn.commit()
        finally:
            conn.close()

    def _write_imported_blob(self, blob_id: str, version: int, blob: bytes | Path) -> None:
        """Write an import's bytes under blob key ``blob_id``, from memory or a local file.

        A file is published rather than read, so a staged import never holds the
        whole artifact in memory.
        """
        if isinstance(blob, Path):
            self.blob_store.publish_blob_from_path(blob_id, version, blob)
            return
        with self.blob_store.open_blob_writer(blob_id, version) as writer:
            writer.write(blob)

    def _drop_import_attempt(self, record: ArtifactVersion, attempt: str | None) -> None:
        """Remove bytes an import wrote for a row it did not insert."""
        if attempt is not None:
            self.blob_store.delete_blob(attempt_blob_id(record.id, attempt), record.version)

    def stage_import_blob(
        self,
        tenant: str | None,
        content_sha256: str,
        source_path: Path,
        byte_size: int,
        *,
        now: float | None = None,
    ) -> None:
        """Hold bytes, already checked against ``content_sha256``, for an import.

        A digest has one ready staging per tenant, which the first import to release it
        ends, whoever staged it. Restaging it refreshes the hold and keeps the bytes
        held, which an import may be reading (the same digest is the same bytes), unless
        they are gone; one that lands after a release or a drop took the staging stages
        its own. Each call also drops this tenant's stagings older than
        ``IMPORT_STAGING_TTL_SECONDS``, an upload that died with them.

        Raises:
            ImportStagingLost: the upload outlasted the TTL and a drop took its row.
        """
        now = time.time() if now is None else now
        effective_tenant = tenant or ""
        token = secrets.token_hex(8)
        key = (effective_tenant, content_sha256, token)
        # The row before the bytes, so bytes that outlive this call are found again.
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT INTO import_staging "
                "(tenant, content_sha256, blob_token, byte_size, staged_at, state) "
                "VALUES (?, ?, ?, ?, ?, 'uploading')",
                (*key, byte_size, now),
            )
            conn.commit()
        finally:
            conn.close()
        self.blob_store.publish_blob_from_path(
            *staged_import_key(tenant, content_sha256, token), source_path
        )
        # Read before the lock, which on SQLite is the whole file's: a ready staging's
        # bytes go only once it is ending, so bytes found gone stay gone.
        held = self._ready_staging(effective_tenant, content_sha256)
        held_lost = held is not None and not self.blob_store.blob_exists(
            *staged_import_key(tenant, content_sha256, held)
        )
        conn = self._get_connection()
        try:
            self._dialect.begin_write(conn, f"vestigo/import-staging/{effective_tenant}")
            mine = conn.execute(f"SELECT state FROM import_staging {_ONE_STAGING}", key).fetchone()
            lost = mine is None or mine["state"] != "uploading"
            if lost:
                # Named again, ending, so a delete of bytes that landed after the drop's
                # is retried by a later drop if it fails.
                conn.execute(
                    "INSERT INTO import_staging "
                    "(tenant, content_sha256, blob_token, byte_size, staged_at, state) "
                    "VALUES (?, ?, ?, ?, ?, 'ending') "
                    f"ON CONFLICT ({_STAGING_KEY}) DO UPDATE SET state = 'ending'",
                    (*key, byte_size, now),
                )
            else:
                ending = self._settle_upload(conn, key, byte_size, now, held if held_lost else None)
            conn.commit()
        finally:
            conn.close()
        if lost:
            self._lose_staging(effective_tenant, content_sha256, token)
        for digest, ending_token in ending:
            try:
                self._end_staging(effective_tenant, digest, ending_token)
            except Exception as exc:
                # Not this upload's to fail; the row stays, so a later staging retries it.
                logger.warning(
                    "could not drop a staging of %s for tenant %r: %s",
                    digest,
                    effective_tenant,
                    exc,
                )

    @staticmethod
    def _settle_upload(
        conn: StoreConnection,
        key: tuple[str, str, str],
        byte_size: int,
        now: float,
        lost_token: str | None,
    ) -> list[tuple[str, str]]:
        """Under the tenant's staging lock, join the digest's ready staging or make this
        upload it, and take the tenant's stale stagings out of reach. Returns the
        stagings to end: this upload's when it joined, and the stale ones.

        *lost_token* names a ready staging found without its bytes, which ends here.
        """
        tenant, content_sha256, token = key
        if lost_token is not None:
            conn.execute(
                f"UPDATE import_staging SET state = 'ending' {_ONE_STAGING} AND state = 'ready'",
                (tenant, content_sha256, lost_token),
            )
        joined = conn.execute(
            "UPDATE import_staging SET byte_size = ?, staged_at = ? "
            "WHERE tenant = ? AND content_sha256 = ? AND state = 'ready'",
            (byte_size, now, tenant, content_sha256),
        ).rowcount
        new_state = "ending" if joined else "ready"
        conn.execute(f"UPDATE import_staging SET state = ? {_ONE_STAGING}", (new_state, *key))
        # Out of reach under the lock: a restage either refreshed one before this, and
        # it is not stale, or finds none and stages its own; an upload still under way
        # finds its row ending.
        cutoff = now - IMPORT_STAGING_TTL_SECONDS
        stale = conn.execute(
            "SELECT content_sha256, blob_token FROM import_staging "
            "WHERE tenant = ? AND (staged_at < ? OR state = 'ending')",
            (tenant, cutoff),
        ).fetchall()
        conn.execute(
            "UPDATE import_staging SET state = 'ending' WHERE tenant = ? AND staged_at < ?",
            (tenant, cutoff),
        )
        return [(row["content_sha256"], row["blob_token"]) for row in stale]

    def _lose_staging(self, tenant: str, content_sha256: str, token: str) -> NoReturn:
        # Its bytes may have landed after the drop that took its row deleted them.
        self._end_staging(tenant, content_sha256, token)
        raise ImportStagingLost(f"the staging of {content_sha256} was dropped while it uploaded")

    def _end_staging(self, tenant: str, content_sha256: str, token: str) -> None:
        """Delete the bytes of a staging that is ending, then its row.

        A delete that fails leaves the row ending, out of reach, for a later staging's
        drop to retry.
        """
        self.blob_store.delete_blob(*staged_import_key(tenant, content_sha256, token))
        conn = self._get_connection()
        try:
            conn.execute(
                f"DELETE FROM import_staging {_ONE_STAGING}", (tenant, content_sha256, token)
            )
            conn.commit()
        finally:
            conn.close()

    def _ready_staging(
        self, tenant: str, content_sha256: str, conn: StoreConnection | None = None
    ) -> str | None:
        """The token of *tenant*'s staging of the digest an import reads, on *conn* when
        given."""
        own = conn is None
        conn = self._get_connection() if conn is None else conn
        try:
            row = conn.execute(
                "SELECT blob_token FROM import_staging "
                "WHERE tenant = ? AND content_sha256 = ? AND state = 'ready'",
                (tenant, content_sha256),
            ).fetchone()
        finally:
            if own:
                conn.close()
        return None if row is None else row["blob_token"]

    def open_staged_import(self, tenant: str | None, content_sha256: str):
        """A reader for bytes *tenant* staged under *content_sha256*, or ``None``.

        Only the tenant that uploaded them can import them. Nothing holds them while
        they are read: a release or a drop of the staging meanwhile ends the read.
        """
        token = self._ready_staging(tenant or "", content_sha256)
        if token is None:
            return None
        return self.blob_store.open_blob_reader(*staged_import_key(tenant, content_sha256, token))

    def release_staged_import(self, tenant: str | None, content_sha256: str) -> None:
        """End the digest's ready staging, once an import has used it or never will.

        Whichever is ready when it runs, which is the one the import read unless a
        release and a restage came between. Out of reach first, so a restage after it
        stages its own; its bytes, then its row.
        """
        effective_tenant = tenant or ""
        conn = self._get_connection()
        try:
            self._dialect.begin_write(conn, f"vestigo/import-staging/{effective_tenant}")
            token = self._ready_staging(effective_tenant, content_sha256, conn)
            if token is not None:
                conn.execute(
                    f"UPDATE import_staging SET state = 'ending' {_ONE_STAGING}",
                    (effective_tenant, content_sha256, token),
                )
            conn.commit()
        finally:
            conn.close()
        if token is not None:
            self._end_staging(effective_tenant, content_sha256, token)

    def import_artifact(
        self,
        record: ArtifactVersion,
        blob: bytes | Path | None,
        requires: Collection[tuple[str, int]] = (),
    ) -> ImportedArtifact:
        """Copy an artifact from another store, keeping its id and version.

        The version is preserved because lineage edges name ``id@v=N``;
        ``create_artifact`` would renumber. The row is written as in the source,
        including ``provenance_hash``, ``principal`` and ``created_at``; ``requires`` is
        what it needs here (see :meth:`create_artifact`), recorded with the row.

        Returns where the record landed. When the store already holds that exact
        ``id@v=N``, or the same computation under another id (one ready row per
        ``(tenant, provenance_hash)``), nothing is written and the existing row is
        returned, so descendants can point at it; the existing row is never
        superseded, since it may be named or published. A ``failed`` row at the exact
        key is the one exception: a ready or superseded record fills it in, bytes
        included, and is reported ``written``.

        ``blob=None`` is only for a record the store already holds with its bytes, or
        a ``failed`` one: a ready row without bytes would be served as a cache hit.

        Bytes are written before the row, so a crash leaves collectable bytes with no
        row rather than a ready row with no bytes that no retry would repair. They go
        under a key of their own, recorded on the row, so an import that loses a race
        for the same ``id@v=N`` cannot overwrite the bytes of the one that won. The
        check inside the write transaction is authoritative.

        Raises:
            ArtifactImportConflict: the id is another tenant's, or ``id@v=N`` holds a
                different computation here.
            ArtifactImportInProgress: ``id@v=N`` is being built here.
            ValueError: the id is unsafe, ``state`` is not ``ready``, ``superseded``
                or ``failed``, ``input_versions`` is not a JSON object, a result
                arrives with no bytes for a row that has none, or the bytes written
                would not hash to the recorded ``content_sha256``.
        """
        reject_unsafe_artifact_id(record.id)
        record = self._checked_import(record)
        needs_bytes = record.state in _RESULT_STATES
        conn = self._get_connection()
        try:
            no_op = self._import_no_op(conn, record)
        finally:
            conn.close()
        if no_op is not None:
            if blob is None and needs_bytes and not self.blob_exists(no_op.id, no_op.version):
                raise ValueError(
                    f"{record.id}@v={record.version} carries no bytes, and "
                    f"{no_op.ref} here has none either"
                )
            self._complete_imported(no_op, record, blob)
            self._note_use_if_there(no_op.id, no_op.version)
            return no_op
        if blob is None and needs_bytes:
            raise ValueError(
                f"{record.id}@v={record.version} is {record.state} but carries no bytes"
            )

        # The source's digest travels with the row. The bytes are held to it before
        # anything is written: a version becoming ready with the same digest reads them
        # in place of its own (blob_of), so they must be the bytes it names.
        digest = record.content_sha256
        attempt = None
        if blob is not None:
            actual = _digest_of(blob)
            if digest and actual != digest:
                raise ValueError(
                    f"{record.id}@v={record.version} records digest {digest[:12]}…, "
                    f"but its bytes hash to {actual[:12]}…"
                )
            digest = actual
            attempt = secrets.token_hex(16)
            self._write_imported_blob(attempt_blob_id(record.id, attempt), record.version, blob)
        replaced_blob: tuple[str, int] | None = None
        conn = self._get_connection()
        try:
            self._hold_off_sweeps(conn)
            self._dialect.begin_write(conn, record.id)
            try:
                no_op = self._import_no_op(conn, record)
            except ArtifactImportConflict:
                self._drop_import_attempt(record, attempt)
                raise
            if no_op is not None:
                conn.commit()
                self._drop_import_attempt(record, attempt)
                self._note_use_if_there(no_op.id, no_op.version)
                return no_op

            # Not a no-op, so a row at this key is a failed one this result fills in.
            failed = conn.execute(
                "SELECT blob_attempt FROM artifact_versions WHERE id = ? AND version = ?",
                (record.id, record.version),
            ).fetchone()
            try:
                filled = 0
                if failed is not None:
                    filled = conn.execute(
                        """
                        UPDATE artifact_versions
                        SET state = ?, schema_json = ?, row_count = ?, byte_size = ?,
                            content_sha256 = ?, blob_attempt = ?, last_used_at = ?,
                            input_versions = COALESCE(input_versions, ?)
                        WHERE id = ? AND version = ? AND state = 'failed'
                        """,
                        (
                            record.state,
                            record.schema_json,
                            record.row_count,
                            record.byte_size,
                            digest,
                            attempt,
                            time.time(),
                            record.input_versions,
                            record.id,
                            record.version,
                        ),
                    ).rowcount
                if filled and failed is not None:
                    old_attempt = failed["blob_attempt"]
                    replaced_blob = (
                        attempt_blob_id(record.id, old_attempt) if old_attempt else record.id,
                        record.version,
                    )
                else:
                    # No row, or the failed one went (``cleanup_failed``) since the read.
                    # The copy keeps the source's created_at, which is when the result
                    # was computed; its last use is now, so retention does not read a
                    # chain someone just copied here as long idle.
                    conn.execute(
                        """
                        INSERT INTO artifact_versions
                            (id, version, state, provenance_hash, schema_json, row_count,
                             byte_size, created_at, transform_spec, input_versions,
                             tenant, principal, content_sha256, last_used_at, blob_attempt)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.id,
                            record.version,
                            record.state,
                            record.provenance_hash,
                            record.schema_json,
                            record.row_count,
                            record.byte_size,
                            record.created_at,
                            record.transform_spec,
                            record.input_versions,
                            record.tenant if record.tenant is not None else "",
                            record.principal,
                            digest,
                            time.time(),
                            attempt,
                        ),
                    )
                self._write_requirements(conn, record.id, record.version, record.tenant, requires)
                conn.commit()
            except self._dialect.integrity_error:
                # Another id landed this computation ready between the check and the
                # write: the lock is per id, so on Postgres the two do not queue.
                conn.rollback()
                replaced_blob = None
                no_op = self._import_no_op(conn, record)
                if no_op is None:
                    raise
                conn.commit()
        finally:
            conn.close()

        if no_op is not None:
            self._drop_import_attempt(record, attempt)
            self._note_use_if_there(no_op.id, no_op.version)
            return no_op
        if replaced_blob is not None:
            # What the failed run left, unless another version reads it; the row now reads
            # the import's bytes.
            self._drop_unread([replaced_blob])
        return ImportedArtifact(record.id, record.version, written=True)

    @staticmethod
    def _checked_import(record: ArtifactVersion) -> ArtifactVersion:
        """*record* with its state checked and ``input_versions`` parsed and re-serialized.

        Only the import path writes these as given; one unparsable ``input_versions``
        would break every store-wide lineage read.

        Raises:
            ValueError: the state is not one a stored version can arrive in, or
                ``input_versions`` is not a JSON object.
        """
        if record.state not in (*_RESULT_STATES, "failed"):
            raise ValueError(
                f"{record.id}@v={record.version}: cannot import a version in state {record.state!r}"
            )
        if not record.input_versions:
            return replace(record, input_versions=None)
        try:
            parsed = json.loads(record.input_versions)
        except ValueError:
            parsed = None
        if not isinstance(parsed, dict):
            raise ValueError(f"{record.id}@v={record.version}: input_versions is not a JSON object")
        return replace(record, input_versions=json.dumps(parsed))

    def finalize_artifact(
        self,
        artifact_id: str,
        version: int,
        schema_json: str,
        row_count: int | None,
        byte_size: int,
        content_sha256: str | None = None,
        *,
        blob_attempt: str | None = None,
        fence: BuildFence | None = None,
    ) -> ArtifactVersion | None:
        """:meth:`finalize_and_set_name` with no name."""
        return self.finalize_and_set_name(
            artifact_id,
            version,
            schema_json,
            row_count,
            byte_size,
            content_sha256=content_sha256,
            blob_attempt=blob_attempt,
            fence=fence,
        )

    def find_version_by_provenance(
        self, artifact_id: str, provenance_hash: str, tenant: str | None = None
    ) -> ArtifactVersion | None:
        """Return this artifact's newest version carrying ``provenance_hash``.

        Unlike :meth:`find_by_provenance` this stays inside one id and counts
        superseded versions, which is how a result returns after being overtaken.
        Tenant-scoped; tenantless rows are stored as ``''``.
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                f"""
                SELECT {_VERSION_COLUMNS}
                FROM artifact_versions
                WHERE id = ? AND provenance_hash = ? AND tenant = ?
                  AND state IN ('ready', 'superseded')
                ORDER BY version DESC
                LIMIT 1
                """,
                (artifact_id, provenance_hash, tenant if tenant is not None else ""),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            return _version_from_row(row)
        finally:
            conn.close()

    def versions_of_computation(
        self, computation_key: str, tenant: str | None = None
    ) -> list[ArtifactVersion]:
        """Every stored output of one bound computation, whatever its labels (ADR 002 §7.1).

        The ready and superseded versions of *tenant* created with this
        ``computation_key``, oldest first.
        """
        conn = self._get_connection()
        try:
            return self._versions_where(
                conn,
                "computation_key = ? AND tenant = ? AND state IN ('ready', 'superseded')",
                (computation_key, tenant if tenant is not None else ""),
            )
        finally:
            conn.close()

    def promote_version(
        self, artifact_id: str, version: int, tenant: str | None = None
    ) -> ArtifactVersion | None:
        """Re-record an existing version so it becomes the artifact's latest.

        Writes a new version with the same provenance, spec, lineage, requirements and
        blob, then finalizes it, superseding the source; the result matches a recompute
        without the computing. It keeps the source's ``computation_key`` but belongs to
        no release (``release_id`` is ``None``). Returns ``None`` when the source version
        or its blob is gone, so the caller recomputes. :meth:`stage_promotion` writes the
        same copy for a release to make current with others.

        Raises:
            ArtifactIdTaken: If ``artifact_id`` belongs to another tenant than *tenant*,
                as :meth:`create_artifact` refuses.
        """
        staged = self.stage_promotion(artifact_id, version, tenant=tenant)
        if staged is None:
            return None
        # Canonical, not finalize_artifact: the caller resolves by *this* id, and dedup onto
        # another id holding the provenance (two notebooks running the same cell) would drop the
        # copy just written for that id's bytes.
        (finalized,) = self.finalize_canonical_together([staged])
        return finalized

    def stage_promotion(
        self,
        artifact_id: str,
        version: int,
        *,
        release_id: str | None = None,
        tenant: str | None = None,
    ) -> StagedVersion | None:
        """Write :meth:`promote_version`'s copy and leave it ``building``, under *release_id*.

        A revert whose outputs must become current together, or not at all, stages a
        copy of each under a ``final`` release and has
        :meth:`ReleaseStore.accept <vestigo.releases.ReleaseStore.accept>` promote them in
        one transaction. Returns the :class:`StagedVersion` to accept, or ``None``,
        writing nothing, when the source version or its blob is gone or the source is not
        a result. A copy whose bytes fail to write raises and leaves its row ``building``
        under the release, which then cannot be accepted: a partial revert is abandoned,
        never made current. A sweep spares the source until its bytes are copied; an
        explicit :meth:`delete_artifact` does not wait, as it does not ask what requires a
        version, and on a backend reading in ranges the copy then fails.

        Raises:
            ArtifactIdTaken: If ``artifact_id`` belongs to another tenant than *tenant*,
                as :meth:`create_artifact` refuses.
            ValueError: If *release_id* is not an unsettled ``final`` release of *tenant*. A copy is
                its id's current value once accepted, and a checkpoint's outputs are
                what ``collectable_checkpoints`` hands a sweep when a newer one lands.
        """
        if release_id is not None:
            conn = self._get_connection()
            try:
                release = conn.execute(
                    "SELECT kind, state FROM build_releases WHERE release_id = ?", (release_id,)
                ).fetchone()
            finally:
                conn.close()
            if (
                release is None
                or release["kind"] != "final"
                or release["state"]
                not in (
                    "preparing",
                    "prepared",
                )
            ):
                raise ValueError(f"release {release_id} is not an unsettled final release")
        source = self.get_artifact(artifact_id, version)
        if source is None:
            return None
        if source.state not in _RESULT_STATES:
            # A building row may be a partial or abandoned write and a failed
            # one was rejected on purpose; neither is a result to make current.
            return None
        # Open the source before registering anything. A blob that has gone
        # missing must leave no trace behind: registering the row first would
        # strand a ``building`` version pointing at nothing when the read fails.
        reader_cm = self.open_blob_reader(artifact_id, version)
        if reader_cm is None:
            return None

        # Entered here, not at the copy: refusing the id or a failed transaction below
        # must close it too, and on an object store it is an open response body.
        with reader_cm as reader:
            conn = self._get_connection()
            try:
                self._hold_off_sweeps(conn)
                new_version, was_minted = self._next_version(conn, artifact_id, tenant)
                if release_id is not None:
                    self._stage_under(conn, release_id, tenant, final=True)
                # The source again, locked as a pointer's target is: a sweep or a delete
                # that took it since the look above leaves no row, and one that comes
                # after waits for the copy's row and the edges below.
                lock = "" if self._dialect.name == "sqlite" else " FOR SHARE"
                held = conn.execute(
                    f"SELECT state FROM artifact_versions WHERE id = ? AND version = ?{lock}",
                    (artifact_id, version),
                ).fetchone()
                if held is None or held["state"] not in _RESULT_STATES:
                    conn.rollback()
                    return None
                conn.execute(
                    """
                    INSERT INTO artifact_versions
                        (id, version, state, provenance_hash, created_at,
                         transform_spec, input_versions, tenant, principal, minted,
                         computation_key, release_id, definition_id)
                    VALUES (?, ?, 'building', ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        (SELECT definition_id FROM artifact_versions
                         WHERE id = ? AND version = ?))
                    """,
                    # A release_id only for a release that makes the copy current: readers
                    # of one (its bundle, the checkpoints a sweep may collect) count it.
                    # The node that produced the source produced the copy.
                    (
                        artifact_id,
                        new_version,
                        source.provenance_hash,
                        time.time(),
                        source.transform_spec,
                        source.input_versions,
                        source.tenant if source.tenant is not None else "",
                        source.principal,
                        was_minted,
                        source.computation_key,
                        release_id,
                        artifact_id,
                        version,
                    ),
                )
                # What the source requires (a folder's files), the copy requires: retention
                # would otherwise take them from under the current value.
                conn.execute(
                    "INSERT INTO retention_edges "
                    "(tenant, from_artifact_id, from_version, to_artifact_id, to_version) "
                    "SELECT tenant, from_artifact_id, ?, to_artifact_id, to_version "
                    "FROM retention_edges WHERE from_artifact_id = ? AND from_version = ?",
                    (new_version, artifact_id, version),
                )
                # And the source itself, until its bytes are copied: they stream after this
                # commits, and a sweep would otherwise take the source mid-copy, where an
                # object store reading in ranges (GCS, Azure) fails the rest of the copy.
                # The building copy is a root, so the edge holds the source. Dropped after
                # only if inserted here: the source's own edges, copied above, stay.
                holds_source = conn.execute(
                    "INSERT INTO retention_edges "
                    "(tenant, from_artifact_id, from_version, to_artifact_id, to_version) "
                    "VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT (from_artifact_id, from_version, to_artifact_id, to_version) "
                    "DO NOTHING",
                    (
                        source.tenant if source.tenant is not None else "",
                        artifact_id,
                        new_version,
                        artifact_id,
                        version,
                    ),
                ).rowcount
                conn.commit()
            finally:
                conn.close()

            # Streamed, not read_blob/write_blob: an artifact can be a multi-GB frame, and
            # pulling it through process memory (a full download and re-upload on object
            # stores) to re-point a pointer would cost more than the run this avoids.
            from vestigo.blob_store import BLOB_STREAM_CHUNK_BYTES

            copied = 0
            try:
                with self.blob_store.open_blob_writer(artifact_id, new_version) as writer:
                    # Hashed in passing: the bytes go by anyway, and reading them again for
                    # the digest would be wasteful.
                    hasher = hashlib.sha256()
                    while chunk := reader.read(BLOB_STREAM_CHUNK_BYTES):
                        writer.write(chunk)
                        hasher.update(chunk)
                        copied += len(chunk)
            except BaseException:
                # Copied or not, the copy needs its source no longer; the copy's own
                # error is the one to raise. A crash before this leaves the edge on a
                # building row, which goes with that row.
                if holds_source:
                    try:
                        self._release_copy_source(artifact_id, new_version, version)
                    except self._dialect.operational_error:
                        logger.exception(
                            "stage_promotion: %s@v=%d still holds its source",
                            artifact_id,
                            new_version,
                        )
                raise
            if holds_source:
                self._release_copy_source(artifact_id, new_version, version)

        return StagedVersion(
            artifact_id=artifact_id,
            version=new_version,
            schema_json=source.schema_json or "",
            row_count=source.row_count,
            byte_size=copied,
            content_sha256=hasher.hexdigest(),
        )

    def _release_copy_source(self, artifact_id: str, copy_version: int, version: int) -> None:
        """Drop the edge :meth:`stage_promotion` holds its source by during the copy."""
        conn = self._get_connection()
        try:
            # The edge is a row a sweep's claim may delete with a demoted copy.
            self._hold_off_sweeps(conn)
            conn.execute(
                "DELETE FROM retention_edges "
                "WHERE from_artifact_id = ? AND from_version = ? "
                "AND to_artifact_id = ? AND to_version = ?",
                (artifact_id, copy_version, artifact_id, version),
            )
            conn.commit()
        finally:
            conn.close()

    def _reclaim_blob(
        self, canonical_blob: tuple[str, int], ref: str, artifact_id: str, version: int
    ) -> str:
        """Give a version dedup pointed at *ref*'s bytes (under *canonical_blob*) a copy,
        under a fresh attempt key; returns that attempt, for the row's ``blob_attempt``.

        For a version whose canonical is being deleted: it must keep its bytes. Not under
        its plain key: the finalize that made it a pointer deletes its own blob after
        committing, which may be that key. Opens no connection, so it can run under the
        caller's row locks.

        Raises:
            ValueError: If the canonical's blob is gone, so there is nothing to copy.
        """
        reader_cm = self.blob_store.open_blob_reader(*canonical_blob)
        if reader_cm is None:
            raise ValueError(f"{artifact_id}@v={version} reads {ref}, whose blob is gone")
        from vestigo.blob_store import BLOB_STREAM_CHUNK_BYTES

        attempt = secrets.token_hex(16)
        writer = self.blob_store.open_blob_writer(attempt_blob_id(artifact_id, attempt), version)
        with reader_cm as src, writer as dst:
            while chunk := src.read(BLOB_STREAM_CHUNK_BYTES):
                dst.write(chunk)
        return attempt

    def finalize_canonical_together(
        self, staged: list[StagedVersion]
    ) -> list[ArtifactVersion | None]:
        """Make several ``building`` versions ready in one transaction, all or none.

        For the outputs of one notebook cell run: finalized one at a time, a crash in
        between would leave values from two runs current together. Each becomes the
        single ready row for its ``(tenant, provenance_hash)`` under its own id,
        superseding any other. One whose bytes another version already stores reads
        them there (:meth:`_share_equal_bytes`), and its own are deleted after the commit.

        Raises:
            ValueError: If a version is not found, not in "building" state, has no
                bytes stored, or is staged twice; none is made ready.
        """
        if not staged:
            return []
        # One HEAD each, before any lock: a ready row with nothing stored would be served
        # as a cache hit. Existence only; an acceptance also compares sizes.
        for item in staged:
            if not self.blob_store.blob_exists(item.artifact_id, item.version):
                raise _no_bytes_error(item.artifact_id, item.version)
        # Flushed whoever wrote them: an adopt with durable=False may have left them unsynced.
        gone = self.blob_store.sync_blobs([(s.artifact_id, s.version) for s in staged])
        if gone:
            raise _no_bytes_error(*gone[0])
        verified = self._verified_sharing([(s, (s.artifact_id, s.version)) for s in staged])
        # Retried: a keyed advisory lock only serializes writers sharing an artifact id, so a
        # writer under another id can commit a ready row with our provenance between our
        # supersede and our promote, and the uniqueness index rejects us.
        unread: list[tuple[str, int]] = []
        for attempt in range(_CANONICAL_PROMOTE_ATTEMPTS):
            conn = self._get_connection()
            try:
                # Before any lock, so no sweep batch deletes a blob these versions come to read.
                self._hold_off_sweeps(conn)
                self._dialect.begin_write(conn, staged[0].artifact_id)
                self._promote_staged(conn, staged, time.time())
                unread = self._share_equal_bytes(conn, staged, verified)
                conn.commit()
                break
            except self._dialect.integrity_error:
                conn.rollback()
                if attempt == _CANONICAL_PROMOTE_ATTEMPTS - 1:
                    raise
            finally:
                conn.close()
        self._drop_unread(unread)
        return [self.get_artifact(item.artifact_id, item.version) for item in staged]

    @staticmethod
    def _promote_staged(conn: StoreConnection, staged: list[StagedVersion], now: float) -> None:
        """Make staged rows ready on the caller's transaction, each superseding its key's holder.

        Raises:
            ValueError: a row is missing, not ``building``, or staged twice; the
                transaction is rolled back.
        """
        seen: set[tuple[str, int]] = set()
        for item in staged:
            if (item.artifact_id, item.version) in seen:
                conn.rollback()
                raise ValueError(f"Artifact {item.artifact_id}@v={item.version} is staged twice")
            seen.add((item.artifact_id, item.version))
        rows: list[tuple[Any, StagedVersion]] = []
        for item in staged:
            row = conn.execute(
                "SELECT provenance_hash, tenant, state FROM artifact_versions "
                "WHERE id = ? AND version = ?",
                (item.artifact_id, item.version),
            ).fetchone()
            if row is None or row["state"] != "building":
                conn.rollback()
                raise ValueError(
                    f"Artifact {item.artifact_id}@v={item.version} not in building state"
                )
            rows.append((row, item))
        # In one order whatever the caller's: two runs promoting the same provenances
        # in opposite orders would otherwise each wait on the other's unique-index
        # entry, and Postgres aborts one with a deadlock, which nothing retries.
        rows.sort(key=lambda pair: (pair[0]["provenance_hash"], pair[1].artifact_id))
        for row, item in rows:
            conn.execute(
                """
                UPDATE artifact_versions SET state = 'superseded'
                WHERE provenance_hash = ? AND state = 'ready'
                  AND COALESCE(tenant, '') = COALESCE(?, '')
                  AND NOT (id = ? AND version = ?)
                """,
                (row["provenance_hash"], row["tenant"], item.artifact_id, item.version),
            )
            conn.execute(
                """
                UPDATE artifact_versions
                SET state = 'ready', schema_json = ?, row_count = ?, byte_size = ?,
                    content_sha256 = ?, last_used_at = ?
                WHERE id = ? AND version = ?
                """,
                (
                    item.schema_json,
                    item.row_count,
                    item.byte_size,
                    item.content_sha256,
                    now,
                    item.artifact_id,
                    item.version,
                ),
            )

    def _share_equal_bytes(
        self,
        conn: StoreConnection,
        staged: Sequence[StagedVersion],
        verified: Mapping[tuple[str, int], Collection[str]],
    ) -> list[tuple[str, int]]:
        """Point each of *staged*, made ready on the caller's transaction, at another
        version of its tenant storing its bytes (``blob_of``), an earlier one of *staged*
        included; return the blob keys they no longer read, for the caller to delete once
        it has committed. Only at a key :meth:`_verified_sharing` hashed for it, in
        *verified*; any other keeps its own bytes.

        After the caller's last wait on a version row or index entry (_lock_sharing): it
        takes only a holder's share lock, without waiting, and writes rows the caller's
        UPDATEs already hold, which also makes one of *staged* a holder no delete can
        take meanwhile.
        """
        unread: list[tuple[str, int]] = []
        # One of *staged* reads an earlier one's bytes, never a later's: two reading
        # each other would leave neither's.
        keys = sorted((item.artifact_id, item.version) for item in staged)
        by_key = {(item.artifact_id, item.version): item for item in staged}
        for at, key in enumerate(keys):
            item = by_key[key]
            row = conn.execute(
                "SELECT tenant, blob_attempt FROM artifact_versions WHERE id = ? AND version = ?",
                key,
            ).fetchone()
            if row is None:
                continue  # deleted before the caller's UPDATE reached it: nothing to share
            shared = self._equal_bytes(
                conn, row["tenant"], item.content_sha256, item.byte_size, keys[at:]
            )
            if shared is None or shared[1] not in verified.get(key, ()):
                continue
            if not self._lock_sharing(conn, *shared):
                continue
            conn.execute(
                "UPDATE artifact_versions SET blob_of = ? WHERE id = ? AND version = ?",
                (shared[1], *key),
            )
            unread.append(_own_blob_key(*key, row["blob_attempt"]))
        return unread

    @staticmethod
    def _versions_where(
        conn: StoreConnection, where: str, params: tuple[SqlValue, ...]
    ) -> list[ArtifactVersion]:
        """The versions matching a condition, on the caller's connection, oldest first."""
        rows = conn.execute(
            f"""
            SELECT {_VERSION_COLUMNS}
            FROM artifact_versions WHERE {where}
            ORDER BY created_at, id, version
            """,
            params,
        ).fetchall()
        return [_version_from_row(row) for row in rows]

    def finalize_and_set_name(
        self,
        artifact_id: str,
        version: int,
        schema_json: str,
        row_count: int | None,
        byte_size: int,
        name: str | None = None,
        tenant: str | None = None,
        *,
        content_sha256: str | None = None,
        blob_attempt: str | None = None,
        fence: BuildFence | None = None,
    ) -> ArtifactVersion | None:
        """Mark a building artifact ready after its blob is written, and set ``name`` (if
        given) to it in the same transaction.

        Idempotent: a retry on a version already ready or superseded returns it, or the
        canonical it reads. When a different id already holds this ``(tenant,
        provenance_hash)`` ready, this version is marked superseded, its blob is
        dropped for the existing one's (still readable by its own id and version), the
        name points at the existing one, and it is returned; the existing one is locked
        first, and when it is gone by then this version becomes ready instead. Another
        ready version of the same id is superseded, a race with it included.

        ``content_sha256`` saves rehashing the blob when the caller has it.
        ``blob_attempt`` records which attempt's bytes the version reads. ``fence``
        runs inside the transaction for a transform build and must confirm the lease
        before anything commits.

        Raises:
            ArtifactNotFoundError: The artifact does not exist, or *name* is given and
                the artifact's tenant is one the caller cannot name in; one error for both.
            ValueError: If the artifact is not in "building" state, or would become ready
                with no bytes stored (it stays building); one overtaken by a duplicate
                reads the duplicate's bytes and needs none. Checked before the write's
                locks: it catches an upload that never landed, not a delete racing the
                finalize. Raised before ``fence`` runs.
            BuildLeaseLost: If ``fence`` found the lease held by another attempt.
        """

        def _commit_through_fence(conn: StoreConnection, target_id: str, target_v: int) -> None:
            if fence is not None and not fence(conn, target_id, target_v):
                conn.rollback()
                raise BuildLeaseLost(
                    f"{artifact_id}@v={version}: the build's lease is held by another attempt"
                )
            conn.commit()

        # Sweeps are held off just before the first lock on each path below, not here:
        # find_by_provenance takes a nested connection, which a held lock refuses, and
        # the digest reads the whole blob, which would hold every sweep off meanwhile.
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT id, version, state, provenance_hash, tenant, superseded_by
                FROM artifact_versions
                WHERE id = ? AND version = ?
                """,
                (artifact_id, version),
            )
            row = cursor.fetchone()
            if row is None:
                raise ArtifactNotFoundError(f"Artifact {artifact_id}@v={version} not found")

            # Already finalized: a retry gets what the first call returned, the row
            # itself (ready, or superseded since by a refresh of its id) or, for one a
            # duplicate build overtook, the canonical it reads.
            if row["state"] in _RESULT_STATES:
                canonical = (artifact_id, version)
                if row["superseded_by"]:
                    canonical = _split_ref(row["superseded_by"])
                if name:
                    artifact_tenant = row["tenant"] if row["tenant"] else None
                    if not self._can_assign_name_for_tenant(artifact_tenant, tenant):
                        raise ArtifactNotFoundError(f"Artifact {artifact_id}@v={version} not found")
                    self._hold_off_sweeps(conn)
                    # As every other name write locks its target: a delete waits, and on
                    # SQLite the name's previous target is read under the write lock.
                    if self._lock_target(conn, *canonical) is None:
                        raise ArtifactNotFoundError(f"Artifact {artifact_id}@v={version} not found")
                    self._set_name_in_connection(conn, name, *canonical, tenant)
                _commit_through_fence(conn, *canonical)
                return self.get_artifact(*canonical)

            if row["state"] != "building":
                raise ValueError(
                    f"Artifact {artifact_id}@v={version} not in building state "
                    f"(state={row['state']})"
                )

            provenance_hash = row["provenance_hash"]
            artifact_tenant = row["tenant"]
            normalized_artifact_tenant = artifact_tenant if artifact_tenant else None

            if name and not self._can_assign_name_for_tenant(normalized_artifact_tenant, tenant):
                raise ArtifactNotFoundError(f"Artifact {artifact_id}@v={version} not found")

            digest = content_sha256
            checked = False

            def _finalized_since() -> bool:
                found = conn.execute(
                    "SELECT state FROM artifact_versions WHERE id = ? AND version = ?",
                    (artifact_id, version),
                ).fetchone()
                return found is not None and found["state"] != "building"

            def _answer_as_a_retry(*, same_attempt: bool = False) -> ArtifactVersion | None:
                # Another process finalized it, perhaps into a pointer: answer as a retry
                # would, the canonical named. A row never returns to building, so the retry
                # does not come back here. One under this attempt answers through the
                # fence, which says whether the attempt still holds the build.
                conn.rollback()
                if fence is not None and not same_attempt:
                    raise BuildLeaseLost(
                        f"{artifact_id}@v={version} was finalized by another attempt"
                    )
                return self.finalize_and_set_name(
                    artifact_id,
                    version,
                    schema_json,
                    row_count,
                    byte_size,
                    name,
                    tenant,
                    content_sha256=digest,
                    blob_attempt=blob_attempt,
                    fence=fence,
                )

            for attempt in range(_CANONICAL_PROMOTE_ATTEMPTS):
                # Two builds with the same (tenant, provenance_hash) can complete at once.
                existing = self.find_by_provenance(provenance_hash, tenant=artifact_tenant)
                if existing is not None and existing.id != artifact_id:
                    # Locked before this version points at it: a delete of the canonical
                    # then waits for the commit and finds the pointer, or went first.
                    self._hold_off_sweeps(conn)
                    if self._lock_ready(conn, existing.id, existing.version):
                        # Another artifact has this provenance: this one is overtaken and the
                        # name points at the existing one.
                        duplicate_blob = self._supersede_duplicate(
                            conn,
                            artifact_id,
                            version,
                            schema_json,
                            row_count,
                            existing,
                            blob_attempt,
                        )
                        if name:
                            self._set_name_in_connection(
                                conn, name, existing.id, existing.version, tenant
                            )
                        _commit_through_fence(conn, existing.id, existing.version)
                        self._drop_unread([duplicate_blob])
                        return existing
                    # Deleted or retired since the lookup: this version is the answer now.
                    conn.rollback()
                    existing = None

                if not checked:
                    # Its reads only: on Postgres the transaction would sit idle through the
                    # hashing below.
                    conn.rollback()
                    # Resolved once, so the bytes synced are the bytes checked: a pointer
                    # another process wrote reads its canonical's.
                    blob_key = self._blob_key(artifact_id, version, blob_attempt)
                    computed = digest is None
                    if digest is None:
                        # Recorded here, not at write time: every write path (bytes, streamed
                        # writer, file, import) arrives here, and this is the moment the bytes
                        # become final.
                        digest = self._streamed_digest(*blob_key)
                        stored = digest is not None
                    else:
                        # The caller's digest is no proof the bytes landed: a lost upload or a
                        # crashed writer would leave a ready row a cache hit serves with nothing.
                        stored = self.blob_store.blob_exists(*blob_key)
                    # Flushed whoever wrote them: an adopt with durable=False may not have.
                    if not stored or self.blob_store.sync_blobs([blob_key]):
                        # Another request under the same attempt may have finalized it since
                        # the first look and, sharing, dropped the bytes this one would check.
                        if _finalized_since():
                            return _answer_as_a_retry(same_attempt=True)
                        raise _no_bytes_error(artifact_id, version)
                    assert digest is not None  # stored, so hashed above or the caller's
                    own = StagedVersion(
                        artifact_id, version, schema_json, row_count, byte_size, digest
                    )
                    verified = self._verified_sharing(
                        [(own, blob_key)], {blob_key: digest} if computed else None
                    )
                checked = True

                self._hold_off_sweeps(conn)
                if existing is not None:
                    # Same id, another ready version with the same provenance: a refresh rebuild.
                    # Supersede it so the rebuild becomes canonical, since the partial unique
                    # index allows only ONE ready row per (tenant, provenance_hash). The old
                    # version stays fetchable by explicit (id, version).
                    conn.execute(
                        """
                        UPDATE artifact_versions
                        SET state = 'superseded'
                        WHERE id = ? AND version = ? AND state = 'ready'
                        """,
                        (existing.id, existing.version),
                    )

                try:
                    cursor = conn.execute(
                        """
                        UPDATE artifact_versions
                        SET state = 'ready', schema_json = ?, row_count = ?, byte_size = ?,
                            content_sha256 = ?, blob_attempt = ?, last_used_at = ?
                        WHERE id = ? AND version = ? AND state = 'building'
                        """,
                        (
                            schema_json,
                            row_count,
                            byte_size,
                            digest,
                            blob_attempt,
                            # Idle time counts from now: a long build would otherwise finalize
                            # looking idle since it started and be the first a sweep collects.
                            time.time(),
                            artifact_id,
                            version,
                        ),
                    )
                    if cursor.rowcount == 0:
                        return _answer_as_a_retry()

                    # Bytes another version already stores are read there, not kept twice;
                    # after the UPDATE above, which may wait (_lock_sharing).
                    unread = self._share_equal_bytes(conn, [own], verified)
                    if name:
                        self._set_name_in_connection(conn, name, artifact_id, version, tenant)

                    _commit_through_fence(conn, artifact_id, version)
                    # Only once committed: until then the row read these bytes.
                    self._drop_unread(unread)
                    return self.get_artifact(artifact_id, version)

                except self._dialect.integrity_error:
                    # Another version committed this provenance ready since the lookup: look
                    # again, and point at it or, when it is this id's, refresh over it.
                    conn.rollback()
                    if attempt == _CANONICAL_PROMOTE_ATTEMPTS - 1:
                        raise
        finally:
            conn.close()

    @staticmethod
    def _lock_ready(conn: StoreConnection, artifact_id: str, version: int) -> bool:
        """Lock a ready row until the caller's transaction ends; False if it is not ready."""
        cursor = conn.execute(
            "UPDATE artifact_versions SET last_used_at = last_used_at "
            "WHERE id = ? AND version = ? AND state = 'ready'",
            (artifact_id, version),
        )
        return cursor.rowcount == 1

    def _verified_sharing(
        self,
        outputs: Sequence[tuple[StagedVersion, tuple[str, int]]],
        known: Mapping[tuple[str, int], str] | None = None,
    ) -> dict[tuple[str, int], set[str]]:
        """For each output (a version to make ready, and the blob key its own bytes are
        under) that has bytes to share, the keys it may read in place of its own: those
        whose bytes hash to its digest, its own having hashed to it too. ``known`` holds
        digests the caller already computed of a key's bytes.

        Hashed rather than trusted: a recorded digest is the writer's word, and a key may
        have lost or changed its bytes since, so sharing on the record alone could drop
        the only good copy. Read holding no lock and no transaction, which on Postgres
        would sit idle through the download; only when there is something to share, so
        an output with nothing equal reads nothing. A holder whose bytes cannot be read
        is not shared; an error reading the output's own bytes is raised.
        """
        digests: dict[tuple[str, int], str | None] = dict(known or {})

        def digest_of(key: tuple[str, int]) -> str | None:
            if key not in digests:
                digests[key] = self._streamed_digest(*key)
            return digests[key]

        def holder_digest(key: tuple[str, int]) -> str | None:
            try:
                return digest_of(key)
            except Exception:
                # Another version's bytes: not this write's to fail. It keeps its own.
                logger.warning(
                    "could not read %s@v=%d to share its bytes; keeping a copy", *key, exc_info=True
                )
                digests[key] = None
                return None

        # In _share_equal_bytes' order: an output may read an earlier one's bytes.
        ordered = sorted(outputs, key=lambda output: (output[0].artifact_id, output[0].version))
        earlier: list[tuple[str | None, StagedVersion, tuple[str, int]]] = []
        matched: list[tuple[StagedVersion, tuple[str, int], list[tuple[str, int]]]] = []
        conn = self._get_connection()
        try:
            for item, own in ordered:
                row = conn.execute(
                    "SELECT tenant FROM artifact_versions WHERE id = ? AND version = ?",
                    (item.artifact_id, item.version),
                ).fetchone()
                if row is None or not item.content_sha256:
                    continue
                tenant = row["tenant"] or None
                candidates = [
                    other_own
                    for other_tenant, other, other_own in earlier
                    if other_tenant == tenant
                    and (other.content_sha256, other.byte_size)
                    == (item.content_sha256, item.byte_size)
                ]
                earlier.append((tenant, item, own))
                holder = self._equal_bytes(
                    conn,
                    tenant,
                    item.content_sha256,
                    item.byte_size,
                    [(item.artifact_id, item.version)],
                )
                if holder is not None:
                    candidates.append(_split_ref(holder[1]))
                if candidates:
                    matched.append((item, own, candidates))
            conn.rollback()
        finally:
            conn.close()
        verified: dict[tuple[str, int], set[str]] = {}
        for item, own, candidates in matched:
            if digest_of(own) != item.content_sha256:
                continue
            verified[(item.artifact_id, item.version)] = {
                _key_ref(key) for key in candidates if holder_digest(key) == item.content_sha256
            }
        return verified

    @staticmethod
    def _equal_bytes(
        conn: StoreConnection,
        tenant: str | None,
        content_sha256: str | None,
        byte_size: int | None,
        passed: Sequence[tuple[str, int]],
    ) -> tuple[tuple[str, int], str] | None:
        """A version of *tenant* storing these bytes (digest and size), and the blob key
        they are under (``_key_ref``), for a version to read in place of a copy of its
        own; ``None`` if there is none, or no digest. Never one of *passed*: the reader
        itself, and rows of its call still to share.

        Ready or superseded, never a minted id's or a duplicate's (``superseded_by``),
        which stores none; the lowest ``(id, version)``. Never bytes under an attempt's
        key (``blob_attempt``): a build's signed upload URL may write it again until
        ``build_attempts.writable_until``, which this store cannot see (a build store
        may keep its own database, and forgets a settled attempt).
        """
        if not content_sha256 or byte_size is None:
            return None
        not_passed = "".join(" AND NOT (av.id = ? AND av.version = ?)" for _ in passed)
        row = conn.execute(
            f"""
            SELECT av.id, av.version, {_blob_key_sql("av")} AS blob_key
            FROM artifact_versions av
            WHERE av.content_sha256 = ? AND av.byte_size = ? AND COALESCE(av.tenant, '') = ?
              AND av.state IN ('ready', 'superseded') AND av.minted = 0
              AND av.superseded_by IS NULL AND {_unwritable_key_sql("av")}{not_passed}
            ORDER BY av.id, av.version
            LIMIT 1
            """,
            (content_sha256, byte_size, tenant or "", *(part for key in passed for part in key)),
        ).fetchone()
        return None if row is None else ((row["id"], row["version"]), row["blob_key"])

    def _lock_sharing(self, conn: StoreConnection, holder: tuple[str, int], key: str) -> bool:
        """Lock *holder* shared until the caller's transaction ends, without waiting;
        whether its bytes are still under blob key *key*, one no attempt writes, so
        another version may come to read them there.

        A delete of *holder* waits for this lock, or this finds it gone; a key's bytes
        go only once no version reads them (``_drop_unread``), which then sees the reader
        this lock lets in. On Postgres a holder another writer has locked (a delete, a
        claim, its own finalize) is skipped, and the caller keeps its own bytes: sharing
        must never put a writer in a wait it would not be in without it. Readers share
        the lock, so they never skip each other. On SQLite the write lock, which this
        takes if the caller holds none yet, serializes them all.

        Sharing changes no writer's lock order; it runs after a writer's last wait on a
        version row or index entry and takes only non-waiting share locks. So a writer
        making versions ready (finalize_and_set_name, finalize_canonical_together, an
        acceptance) shares after its supersedes and ready UPDATEs, and then takes only
        locks on no version row (the audit's, a name's, the fence's, the build's). A
        holder it already holds, a row it superseded or an earlier output it made
        ready, is granted at once.
        """
        still = (
            "id = ? AND version = ? AND state IN ('ready', 'superseded') "
            f"AND superseded_by IS NULL AND {_unwritable_key_sql('artifact_versions')} "
            f"AND {_blob_key_sql('artifact_versions')} = ?"
        )
        if self._dialect.name == "sqlite":
            return (
                conn.execute(
                    f"UPDATE artifact_versions SET last_used_at = last_used_at WHERE {still}",
                    (*holder, key),
                ).rowcount
                == 1
            )
        row = conn.execute(
            f"SELECT 1 FROM artifact_versions WHERE {still} FOR SHARE SKIP LOCKED", (*holder, key)
        ).fetchone()
        return row is not None

    @staticmethod
    def _sharing(conn: StoreConnection, key: str) -> list[tuple[str, int]]:
        """The versions whose bytes are under blob key *key* (``_key_ref``), sorted: the
        one that stored them there, unless it went or reads others, and each reading
        them (``blob_of``).

        One statement, so one snapshot: a reader added since is seen with the reader it
        locked (``_lock_sharing``), or not at all.
        """
        blob_id, version = _split_ref(key)
        # The owner by its primary key: the id itself, or the one an attempt's key names.
        suffix = _ATTEMPT_SUFFIX.search(blob_id)
        ids = [blob_id, blob_id[: suffix.start()]] if suffix else [blob_id]
        marks = ", ".join("?" for _ in ids)
        versions = [
            (row["id"], row["version"])
            for row in conn.execute(
                "SELECT id, version, blob_attempt, blob_of FROM artifact_versions "
                "WHERE blob_of = ? "
                "UNION ALL "
                "SELECT id, version, blob_attempt, blob_of FROM artifact_versions "
                f"WHERE version = ? AND id IN ({marks}) "
                "AND blob_of IS NULL AND superseded_by IS NULL",
                (key, version, *ids),
            ).fetchall()
            if row["blob_of"]
            or _own_blob_key(row["id"], row["version"], row["blob_attempt"]) == (blob_id, version)
        ]
        return sorted(versions)

    def _drop_unread(self, keys: Collection[tuple[str, int]]) -> set[tuple[str, int]]:
        """Delete each of the blob *keys* no version reads (``_sharing``); return those
        this call deleted (not one already gone).

        The only way a version's bytes go once the version goes or comes to read
        others'. A key found unread stays so: a version comes to read a key only under
        the lock of one reading it, and nothing writes a key again once nothing reads
        it (an import or a reclaim writes a fresh attempt's key, and a freed version
        number is never handed out again). A delete that fails leaves bytes nothing
        reads, never a version without any.
        """
        unread: set[tuple[str, int]] = set()
        conn = self._get_connection()
        try:
            for key in sorted(set(keys)):
                if not self._sharing(conn, _key_ref(key)):
                    unread.add(key)
        finally:
            conn.close()
        # After the connection: remote deletes would park a pooled slot.
        deleted: set[tuple[str, int]] = set()
        for blob_id, version in sorted(unread):
            try:
                if self.blob_store.delete_blob(blob_id, version):
                    deleted.add((blob_id, version))
            except Exception:
                logger.exception(
                    "could not delete %s@v=%d, which no version reads (bytes orphaned)",
                    blob_id,
                    version,
                )
        return deleted

    def _serialize_audit(self, conn: StoreConnection) -> None:
        """On Postgres, hold the audit lock until commit, so ``seq`` order is commit order.

        A ``BIGSERIAL`` is drawn at insert, so without it two writers can commit out of order and a
        follower of ``read_events`` skips the earlier one for good. Lock order is version rows,
        then this lock, then name rows, as ``delete_artifact`` and ``_lock_target`` take them: a
        writer taking them in another order can deadlock against one of those. SQLite already
        serializes writers.
        """
        if self._dialect.name != "sqlite":
            self._dialect.begin_write(conn, _AUDIT_KEY)

    def _audit_in_connection(
        self,
        conn: StoreConnection,
        *,
        action: str,
        name: str | None = None,
        alias: str | None = None,
        artifact_id: str | None = None,
        from_artifact_id: str | None = None,
        from_version: int | None = None,
        to_version: int | None = None,
        key: str | None = None,
        value: str | None = None,
        actor: str | None = None,
        tenant: str | None = None,
    ) -> None:
        """Append one registry audit row inside the caller's transaction.

        It commits or rolls back with the mutation it records.
        """
        self._serialize_audit(conn)
        conn.execute(
            """
            INSERT INTO registry_audit
                (at, actor, action, name, alias, artifact_id, from_artifact_id,
                 from_version, to_version, key, value, tenant)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                time.time(),
                actor,
                action,
                name,
                alias,
                artifact_id,
                from_artifact_id,
                from_version,
                to_version,
                key,
                value,
                tenant if tenant is not None else "",
            ),
        )

    def _set_name_in_connection(
        self,
        conn: StoreConnection,
        name: str,
        artifact_id: str,
        version: int,
        tenant: str | None,
        actor: str | None = None,
    ) -> None:
        """Set a name within the caller's transaction."""
        # '' not NULL for personal mode: SQLite NULL != NULL in unique constraints.
        effective_tenant = tenant if tenant is not None else ""

        # Audit: record what the name pointed at before this move, read under the audit
        # lock so no other move commits in between.
        self._serialize_audit(conn)
        cursor = conn.execute(
            "SELECT artifact_id, version FROM artifact_names WHERE name = ? AND tenant = ?",
            (name, effective_tenant),
        )
        previous = cursor.fetchone()
        self._audit_in_connection(
            conn,
            action="name_set",
            name=name,
            artifact_id=artifact_id,
            from_artifact_id=previous["artifact_id"] if previous else None,
            from_version=previous["version"] if previous else None,
            to_version=version,
            actor=actor,
            tenant=tenant,
        )

        conn.execute(
            """
            INSERT INTO artifact_names (name, artifact_id, version, updated_at, tenant)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(tenant, name) DO UPDATE SET
                artifact_id = excluded.artifact_id,
                version = excluded.version,
                updated_at = excluded.updated_at
            """,
            (name, artifact_id, version, time.time(), effective_tenant),
        )

    def _supersede_duplicate(
        self,
        conn: StoreConnection,
        artifact_id: str,
        version: int,
        schema_json: str,
        row_count: int | None,
        existing: ArtifactVersion,
        blob_attempt: str | None,
    ) -> tuple[str, int]:
        """Record a finished build ``existing`` already holds ready under the same provenance.

        Superseded, not failed: the computation succeeded, so the version stays readable
        by the id and version its caller was handed, until retention collects it. It
        reads ``existing``'s bytes through ``superseded_by`` rather than keeping a second
        copy; returns the key of its own blob for the caller to delete once committed.
        """
        conn.execute(
            """
            UPDATE artifact_versions
            SET state = 'superseded', schema_json = ?, row_count = ?, byte_size = ?,
                content_sha256 = ?, blob_attempt = NULL, superseded_by = ?, last_used_at = ?
            WHERE id = ? AND version = ?
            """,
            (
                schema_json,
                row_count,
                existing.byte_size,
                existing.content_sha256,
                f"{existing.id}@v={existing.version}",
                time.time(),
                artifact_id,
                version,
            ),
        )
        return (
            attempt_blob_id(artifact_id, blob_attempt) if blob_attempt else artifact_id
        ), version

    def fail_artifact(self, artifact_id: str, version: int, tenant: str | None = None) -> None:
        """Mark a building version of *tenant* (or a tenantless one) failed.

        A version in any other state is left as it is.

        Raises:
            ArtifactNotFoundError: If the version does not exist or *tenant* may not write it.
        """
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT tenant FROM artifact_versions WHERE id = ? AND version = ?",
                (artifact_id, version),
            ).fetchone()
            row = self._require_writable_target(row, artifact_id, version, tenant)
            conn.execute(
                """
                UPDATE artifact_versions
                SET state = 'failed'
                WHERE id = ? AND version = ? AND state = 'building'
                """,
                (artifact_id, version),
            )
            conn.commit()
        finally:
            conn.close()

    def get_artifact(self, artifact_id: str, version: int) -> ArtifactVersion | None:
        """Get artifact version metadata, or None if not found."""
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                f"""
                SELECT {_VERSION_COLUMNS}
                FROM artifact_versions
                WHERE id = ? AND version = ?
                """,
                (artifact_id, version),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            return _version_from_row(row)
        finally:
            conn.close()

    def id_tenant(self, artifact_id: str) -> str | None:
        """The tenant ('' for none) holding ``artifact_id``, or None for an unused id.

        Any version counts, a ``building`` one included: an upload holds its id from
        the moment its row exists.
        """
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT tenant FROM artifact_versions WHERE id = ? ORDER BY version LIMIT 1",
                (artifact_id,),
            ).fetchone()
        finally:
            conn.close()
        return None if row is None else (row["tenant"] or "")

    def get_latest_version(self, artifact_id: str) -> ArtifactVersion | None:
        """Get the current value of an artifact: its newest ready or superseded version.

        Superseded counts because an id's newest result is superseded when another id
        claims the same provenance (two notebooks with identical cells); it still has
        its bytes.
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                f"""
                SELECT {_VERSION_COLUMNS}
                FROM artifact_versions
                WHERE id = ? AND state IN ('ready', 'superseded')
                ORDER BY version DESC
                LIMIT 1
                """,
                (artifact_id,),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            return _version_from_row(row)
        finally:
            conn.close()

    def list_versions_by_id_prefix(self, prefix: str) -> list[ArtifactVersion]:
        """Every version, in any state, of each artifact whose id starts with ``prefix``.

        Raises:
            ValueError: If ``prefix`` is empty, which would list the whole store.
        """
        if not prefix:
            raise ValueError("an id prefix is required")
        conn = self._get_connection()
        try:
            rows = conn.execute(
                f"""
                SELECT {_VERSION_COLUMNS}
                FROM artifact_versions
                WHERE {_starts_with("id")}
                ORDER BY id, version
                """,
                (prefix, prefix),
            ).fetchall()
        finally:
            conn.close()
        return [_version_from_row(row) for row in rows]

    def list_latest_by_id_prefix(self, prefix: str) -> list[ArtifactVersion]:
        """Return the current value of each artifact whose id starts with ``prefix``.

        Current as in :meth:`get_latest_version`. Sorted by id, so callers can parse a
        numeric suffix such as a loop cell's ``@iter=<k>`` in order.

        Raises:
            ValueError: If ``prefix`` is empty, which would list the whole store.
        """
        if not prefix:
            raise ValueError("an id prefix is required")
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                f"""
                SELECT id, MAX(version) AS max_version
                FROM artifact_versions
                WHERE {_starts_with("id")} AND state IN ('ready', 'superseded')
                GROUP BY id
                ORDER BY id
                """,
                (prefix, prefix),
            )
            rows = cursor.fetchall()
            results: list[ArtifactVersion] = []
            for row in rows:
                version = self.get_artifact(row["id"], row["max_version"])
                if version is not None:
                    results.append(version)
            return results
        finally:
            conn.close()

    def find_by_provenance(
        self,
        provenance_hash: str,
        tenant: str | None = None,
    ) -> ArtifactVersion | None:
        """Find the ready artifact with this provenance hash, or None.

        A tenant id scopes to that tenant; ``None`` or ``""`` scopes to the tenantless
        namespace (``''`` or legacy ``NULL``), never "any tenant", so a tenantless build
        cannot dedup against another tenant's artifact.
        """
        conn = self._get_connection()
        try:
            if tenant:
                cursor = conn.execute(
                    f"""
                    SELECT {_VERSION_COLUMNS}, last_used_at
                    FROM artifact_versions
                    WHERE provenance_hash = ? AND state = 'ready' AND tenant = ?
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (provenance_hash, tenant),
                )
            else:
                cursor = conn.execute(
                    f"""
                    SELECT {_VERSION_COLUMNS}, last_used_at
                    FROM artifact_versions
                    WHERE provenance_hash = ? AND state = 'ready'
                      AND (tenant = '' OR tenant IS NULL)
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (provenance_hash,),
                )
            row = cursor.fetchone()
            if row is None:
                return None
            # A hit is the use retention cares most about: the computation
            # was asked for again and did not have to run.
            self._note_use(conn, row["id"], row["version"], row["last_used_at"])
            return _version_from_row(row)
        finally:
            conn.close()

    def record_use(self, artifact_id: str, version: int, tenant: str | None = None) -> None:
        """Note that ``artifact_id@v=version`` was just used.

        For uses that neither read its bytes nor look it up by provenance, such as
        resolving it as an input, which retention would otherwise not see.

        Raises:
            ArtifactNotFoundError: If the version does not exist or *tenant* may not use it.
        """
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT last_used_at, tenant FROM artifact_versions WHERE id = ? AND version = ?",
                (artifact_id, version),
            ).fetchone()
            row = self._require_writable_target(row, artifact_id, version, tenant)
            self._note_use(conn, artifact_id, version, row["last_used_at"])
        finally:
            conn.close()

    def _note_use_if_there(self, artifact_id: str, version: int) -> None:
        """Note a use of a version the caller just found, unless it went since."""
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT last_used_at FROM artifact_versions WHERE id = ? AND version = ?",
                (artifact_id, version),
            ).fetchone()
            if row is not None:
                self._note_use(conn, artifact_id, version, row["last_used_at"])
        finally:
            conn.close()

    def _note_use(
        self, conn: StoreConnection, artifact_id: str, version: int, last_used_at: float | None
    ) -> None:
        """Record a use, unless one was recorded within ``_USE_RESOLUTION_SECONDS``.

        Advisory: when the write fails (locked file, read-only mount) the read still
        succeeds, and it never waits for a writer: a lookup or a read must not stall
        behind a sweep. SQLite skips the note while another holds the file, Postgres
        while another holds the row. Run it last on *conn*: on SQLite it leaves the
        busy handler off until the connection is closed, and it commits.
        """
        now = time.time()
        if last_used_at is not None and now - last_used_at < _USE_RESOLUTION_SECONDS:
            return
        try:
            if self._dialect.name == "sqlite":
                # The connection is this operation's own and runs nothing after the note,
                # so the busy handler it loses here is not missed by a later statement;
                # its close turns the handler back on for the next caller.
                conn.execute("PRAGMA busy_timeout = 0")
                conn.execute(
                    "UPDATE artifact_versions SET last_used_at = ? WHERE id = ? AND version = ?",
                    (now, artifact_id, version),
                )
            else:
                conn.execute(
                    "UPDATE artifact_versions SET last_used_at = ? WHERE (id, version) IN ("
                    "SELECT id, version FROM artifact_versions WHERE id = ? AND version = ? "
                    "FOR NO KEY UPDATE SKIP LOCKED)",
                    (now, artifact_id, version),
                )
            conn.commit()
        except self._dialect.operational_error as exc:
            conn.rollback()
            logger.debug("Could not note a use of %s@v=%d: %s", artifact_id, version, exc)

    # --- Blob I/O ---

    def _blob_key(
        self,
        artifact_id: str,
        version: int,
        attempt: str | None = None,
        *,
        note_use: bool = False,
    ) -> tuple[str, int]:
        """The ``(id, version)`` a version's bytes are stored under in the blob store.

        A transform build writes each attempt under its own id, so an attempt that
        lost its lease writes bytes nobody reads; the row records the promoted
        attempt. A version a duplicate build overtook has no bytes of its own and
        reads its canonical's (``superseded_by``). One whose bytes another version
        already stored reads them under that one's key (``blob_of``). Everything else
        uses the artifact id. ``attempt`` selects one explicitly.
        """
        if attempt is not None:
            return attempt_blob_id(artifact_id, attempt), version
        conn = self._get_connection()
        try:
            key, uses = self._resolve_blob_key(conn, artifact_id, version)
            # Last: on SQLite a note turns the busy handler off for whatever follows.
            if note_use:
                for use in uses:
                    self._note_use(conn, *use)
        finally:
            conn.close()
        return key

    @staticmethod
    def _resolve_blob_key(
        conn: StoreConnection, artifact_id: str, version: int
    ) -> tuple[tuple[str, int], list[tuple[str, int, float | None]]]:
        """:meth:`_blob_key` read on the caller's connection, with the rows a read uses.

        Reading through a pointer is a use of the canonical too, so retention cannot
        collect the bytes while something still reads them this way. Reading a blob
        another version stored (``blob_of``) is a use of the reader alone: the key
        keeps the bytes, not the version that stored them.
        """
        columns = "blob_attempt, superseded_by, blob_of, last_used_at"
        row = conn.execute(
            f"SELECT {columns} FROM artifact_versions WHERE id = ? AND version = ?",
            (artifact_id, version),
        ).fetchone()
        if row is None:
            return (artifact_id, version), []
        uses = [(artifact_id, version, row["last_used_at"])]
        if row["superseded_by"]:
            artifact_id, version = _split_ref(row["superseded_by"])
            row = conn.execute(
                f"SELECT {columns} FROM artifact_versions WHERE id = ? AND version = ?",
                (artifact_id, version),
            ).fetchone()
            if row is None:
                return (artifact_id, version), uses
            uses.append((artifact_id, version, row["last_used_at"]))
        if row["blob_of"]:
            return _split_ref(row["blob_of"]), uses
        return _own_blob_key(artifact_id, version, row["blob_attempt"]), uses

    def write_blob(
        self, artifact_id: str, version: int, data: bytes, attempt: str | None = None
    ) -> None:
        """Write a version's Arrow IPC bytes, under ``attempt``'s id when given."""
        blob_id = attempt_blob_id(artifact_id, attempt) if attempt else artifact_id
        self.blob_store.write_blob(blob_id, version, data)

    def copy_blob(
        self,
        source_id: str,
        source_version: int,
        artifact_id: str,
        version: int,
        content_sha256: str,
        attempt: str | None = None,
    ) -> bool:
        """Write as a version's bytes (``attempt``'s when given) the bytes version
        ``source_id@v=source_version`` reads, which must record *content_sha256*; False,
        writing nothing, when it does not (or records none), is not a result, is another
        tenant's than the version's, keeps its bytes under a key a build attempt may still
        write, or has no bytes, when the version is not ``building``, or when the bytes
        written do not hash to *content_sha256*.

        For a writer that hashed its output and found it equal to a stored version's
        before keeping it: on the local store the bytes are linked, never copied, and the
        finalize that makes the version ready shares them as it shares any equal bytes
        (``blob_of``), hashing both first. The source's bytes are read wherever they are
        kept (a pointer's canonical, the version it reads them from), and hashed once
        written: the source's record is its writer's word, and its bytes may have
        changed since.
        """
        conn = self._get_connection()
        try:
            source = conn.execute(
                "SELECT state, tenant, content_sha256, superseded_by, blob_of, blob_attempt "
                "FROM artifact_versions WHERE id = ? AND version = ?",
                (source_id, source_version),
            ).fetchone()
            target = conn.execute(
                "SELECT state, tenant FROM artifact_versions WHERE id = ? AND version = ?",
                (artifact_id, version),
            ).fetchone()
            # Whose bytes the source reads: a pointer records none of its own, nor a digest.
            holder = source
            if source is not None and source["superseded_by"]:
                holder = conn.execute(
                    "SELECT content_sha256, blob_of, blob_attempt FROM artifact_versions "
                    "WHERE id = ? AND version = ?",
                    _split_ref(source["superseded_by"]),
                ).fetchone()
        finally:
            conn.close()
        if (
            source is None
            or holder is None
            or target is None
            or source["state"] not in _RESULT_STATES
            or target["state"] != "building"
            or source["tenant"] != target["tenant"]
            or not content_sha256
            or (source["content_sha256"] or holder["content_sha256"]) != content_sha256
            # As ``_equal_bytes``: a build's signed upload URL may write these again.
            or (holder["blob_of"] is None and holder["blob_attempt"] is not None)
        ):
            return False
        key = self._blob_key(source_id, source_version, None, note_use=False)
        blob_id = attempt_blob_id(artifact_id, attempt) if attempt else artifact_id
        if not self.blob_store.copy_blob(*key, blob_id, version):
            return False
        try:
            written = self._streamed_digest(blob_id, version)
        except BaseException:
            self.blob_store.delete_blob(blob_id, version)
            raise
        if written != content_sha256:
            self.blob_store.delete_blob(blob_id, version)
            return False
        return True

    def read_blob(
        self,
        artifact_id: str,
        version: int,
        attempt: str | None = None,
        *,
        note_use: bool = True,
        verify: bool = False,
    ) -> bytes | None:
        """Read a version's Arrow IPC bytes (or ``attempt``'s), or None if not found.

        ``note_use=False`` for a read that is housekeeping, not a use retention should see.
        ``verify=True`` hashes the bytes and raises :class:`BlobNotVerified` unless they
        match the version's recorded ``content_sha256``; a version that records none, or
        is not ready or superseded, raises too, and one with no row reads as None. An
        attempt's bytes have no digest of their own, so ``attempt`` and ``verify`` do
        not go together.
        """
        if verify and attempt is not None:
            raise ValueError("verify checks a version's bytes, not a build attempt's")
        recorded = None
        if verify:
            found = self._verified_key(artifact_id, version, note_use=note_use)
            if found is None:
                return None
            key, recorded = found
        else:
            # Reading a version's bytes is a use; reading one build attempt's
            # bytes (finalize checking what it wrote) is not.
            key = self._blob_key(
                artifact_id, version, attempt, note_use=note_use and attempt is None
            )
        data = self.blob_store.read_blob(*key)
        if verify and data is not None:
            if not recorded:
                raise BlobNotVerified(f"{artifact_id}@v={version} records no digest to verify")
            actual = hashlib.sha256(data).hexdigest()
            if actual != recorded:
                raise BlobNotVerified(
                    f"{artifact_id}@v={version} records digest {recorded[:12]}…, "
                    f"but its bytes hash to {actual[:12]}…"
                )
        return data

    def _verified_key(
        self, artifact_id: str, version: int, *, note_use: bool
    ) -> tuple[tuple[str, int], str | None] | None:
        """The key a verified read reads and the digest to check it against, on one
        connection; ``None`` for a version with no row.

        Raises :class:`BlobNotVerified` for a version not ready or superseded: a building
        one may be finalized between its digest and its bytes. A pointer made while its
        canonical had no digest checks against the canonical's, once that has one.
        """
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT state, content_sha256, superseded_by FROM artifact_versions "
                "WHERE id = ? AND version = ?",
                (artifact_id, version),
            ).fetchone()
            if row is None:
                return None
            if row["state"] not in ("ready", "superseded"):
                raise BlobNotVerified(f"{artifact_id}@v={version} is {row['state']}")
            recorded = row["content_sha256"]
            if not recorded and row["superseded_by"]:
                canonical = conn.execute(
                    "SELECT content_sha256 FROM artifact_versions WHERE id = ? AND version = ?",
                    _split_ref(row["superseded_by"]),
                ).fetchone()
                recorded = canonical["content_sha256"] if canonical is not None else None
            key, uses = self._resolve_blob_key(conn, artifact_id, version)
            # Last: on SQLite a note turns the busy handler off for whatever follows.
            if note_use:
                for use in uses:
                    self._note_use(conn, *use)
        finally:
            conn.close()
        return key, recorded

    def open_blob_reader(self, artifact_id: str, version: int, attempt: str | None = None):
        """Open a streaming reader (context manager) for a blob, or ``None`` if there is none."""
        return self.blob_store.open_blob_reader(
            *self._blob_key(artifact_id, version, attempt, note_use=attempt is None)
        )

    def open_blob_writer(self, artifact_id: str, version: int):
        """Open a streaming blob writer: commits on clean exit, discards on exception."""
        return self.blob_store.open_blob_writer(artifact_id, version)

    def blob_size(self, artifact_id: str, version: int, attempt: str | None = None) -> int | None:
        """Return the size of an artifact blob without materializing it."""
        return self.blob_store.blob_size(*self._blob_key(artifact_id, version, attempt))

    def publish_blob_from_path(
        self, artifact_id: str, version: int, source_path: Path, attempt: str | None = None
    ) -> None:
        """Atomically publish a blob from a prepared local file.

        Blocking; call via ``anyio.to_thread.run_sync``. A build passes its ``attempt``.
        """
        blob_id = attempt_blob_id(artifact_id, attempt) if attempt else artifact_id
        self.blob_store.publish_blob_from_path(blob_id, version, source_path)

    def adopt_blob_file(
        self,
        artifact_id: str,
        version: int,
        source_path: Path,
        attempt: str | None = None,
        *,
        durable: bool = True,
    ) -> None:
        """Publish a complete local file as the blob and consume it (``BlobStore.adopt_blob_file``).

        Blocking; call via ``anyio.to_thread.run_sync``. A build passes its ``attempt``.
        With ``durable=False`` the local store defers its fsyncs to :meth:`sync_blob`; a
        finalize or a release flushes the bytes itself, so the sync only takes that wait
        off their path.
        """
        blob_id = attempt_blob_id(artifact_id, attempt) if attempt else artifact_id
        self.blob_store.adopt_blob_file(blob_id, version, source_path, durable=durable)

    def sync_blob(self, artifact_id: str, version: int, attempt: str | None = None) -> None:
        """Make a blob adopted with ``durable=False`` durable (``BlobStore.sync_blob``).

        Blocking; call via ``anyio.to_thread.run_sync``. Pass the ``attempt`` the adopt had.
        """
        blob_id = attempt_blob_id(artifact_id, attempt) if attempt else artifact_id
        self.blob_store.sync_blob(blob_id, version)

    def delete_attempt_blob(self, artifact_id: str, version: int, attempt: str) -> None:
        """Remove what a build attempt wrote, once it will never be promoted.

        Keeps the bytes while a version reads them: the version promoted from this
        attempt (two finalize requests under one lease share an attempt id), even once
        :meth:`settled_attempts` no longer finds its row.
        """
        self._drop_unread([(attempt_blob_id(artifact_id, attempt), version)])

    def blob_exists(self, artifact_id: str, version: int, attempt: str | None = None) -> bool:
        """Check whether a version's blob (or ``attempt``'s) exists."""
        return self.blob_store.blob_exists(*self._blob_key(artifact_id, version, attempt))

    # --- Name pointers ---

    @classmethod
    def _require_writable_target(
        cls, row: StoreRow | None, artifact_id: str, version: int, tenant: str | None
    ) -> StoreRow:
        """``row``, which exists and ``tenant`` may use, else :class:`ArtifactNotFoundError`.

        Checked before the row's state, which would otherwise describe another tenant's artifact.
        """
        if row is None or not cls._can_assign_name_for_tenant(row["tenant"] or None, tenant):
            raise ArtifactNotFoundError(f"Artifact {artifact_id}@v={version} not found")
        return row

    def _lock_readable_target(
        self, conn: StoreConnection, artifact_id: str, version: int, tenant: str | None
    ) -> None:
        """Lock the version a pointer is about to name (``_lock_target``), refusing one
        *tenant* may not use (:class:`ArtifactNotFoundError`) or that is not readable
        (``ValueError``)."""
        row = self._lock_target(conn, artifact_id, version)
        row = self._require_writable_target(row, artifact_id, version, tenant)
        if row["state"] not in _RESULT_STATES:
            raise ValueError(
                f"Artifact {artifact_id}@v={version} is not readable (state={row['state']})"
            )

    def _lock_target(
        self,
        conn: StoreConnection,
        artifact_id: str,
        version: int,
        columns: str = "state, tenant",
        *,
        locked: bool = False,
    ):
        """The version row a pointer or a hold is about to name, kept until commit.

        A delete or a sweep's claim then waits for the caller, or went first and the
        row reads as missing. Postgres takes the row ``FOR SHARE``, which conflicts
        with both; SQLite takes the write lock before the read, unless *locked* says an
        earlier call on this transaction took it. The lock comes before the audit lock,
        as the delete takes them.
        """
        if self._dialect.name == "sqlite":
            if not locked:
                self._dialect.begin_write(conn, artifact_id)
            suffix = ""
        else:
            suffix = " FOR SHARE"
        return conn.execute(
            f"SELECT {columns} FROM artifact_versions WHERE id = ? AND version = ?{suffix}",
            (artifact_id, version),
        ).fetchone()

    @staticmethod
    def _can_assign_name_for_tenant(
        artifact_tenant: str | None,
        requested_tenant: str | None,
    ) -> bool:
        """Return whether a name in ``requested_tenant`` may point at ``artifact_tenant``.

        Tenantless artifacts are assignable from anywhere. Legacy ``"_default"``
        artifacts are assignable by tenantless requests, which only happens in
        single-tenant deployments.
        """
        if artifact_tenant is None:
            return True
        if artifact_tenant == "_default" and not requested_tenant:
            return True
        return artifact_tenant == requested_tenant

    def set_name(
        self,
        name: str,
        artifact_id: str,
        version: int,
        tenant: str | None = None,
        actor: str | None = None,
    ) -> None:
        """Create or update a name pointer, unique per ``(tenant, name)``.

        A superseded version can be named, as it can be aliased: it is an id's
        current value when another id holds the same computation.

        Raises:
            ArtifactNotFoundError: The target does not exist or belongs to a tenant the
                caller cannot write in; one error for both.
            ValueError: The target is not readable.
        """
        conn = self._get_connection()
        try:
            self._hold_off_sweeps(conn)
            self._lock_readable_target(conn, artifact_id, version, tenant)

            # Upsert + audit in one transaction (shared with the finalize paths).
            try:
                self._set_name_in_connection(conn, name, artifact_id, version, tenant, actor=actor)
            except self._dialect.integrity_error:
                # The names foreign key: the version went after all.
                conn.rollback()
                raise ArtifactNotFoundError(
                    f"Artifact {artifact_id}@v={version} not found"
                ) from None
            conn.commit()
        finally:
            conn.close()

    def find_ready_and_set_name(
        self, provenance_hash: str, name: str, tenant: str | None = None
    ) -> ArtifactVersion | None:
        """Find the ready artifact with this provenance and point ``name`` at it, in one commit.

        Returns it, or ``None`` when none is ready. A refresh can supersede the found
        version before the name moves; the conditional update below then matches no
        row and the lookup runs again, finding the refresh's version.
        """
        while True:
            found = self.find_by_provenance(provenance_hash, tenant=tenant)
            if found is None:
                return None
            conn = self._get_connection()
            try:
                self._hold_off_sweeps(conn)
                # Taken before the audit lock, as finalize takes its row locks: the other order
                # deadlocks against a refresh. A supersede committing later waits on this row.
                claimed = conn.execute(
                    "UPDATE artifact_versions SET last_used_at = ? "
                    "WHERE id = ? AND version = ? AND state = 'ready'",
                    (time.time(), found.id, found.version),
                )
                if claimed.rowcount == 1:
                    self._set_name_in_connection(conn, name, found.id, found.version, tenant)
                    conn.commit()
                    return found
                conn.rollback()
            finally:
                conn.close()

    def names_for_artifact(
        self,
        artifact_id: str,
        version: int,
        tenant: str | None = None,
    ) -> list[str]:
        """Reverse lookup: registry names currently pointing at this version."""
        conn = self._get_connection()
        try:
            effective_tenant = tenant if tenant is not None else ""
            cursor = conn.execute(
                "SELECT name FROM artifact_names "
                "WHERE artifact_id = ? AND version = ? AND tenant = ? ORDER BY name",
                (artifact_id, version, effective_tenant),
            )
            return [row["name"] for row in cursor.fetchall()]
        finally:
            conn.close()

    def resolve_name(
        self,
        name: str,
        tenant: str | None = None,
    ) -> ArtifactVersion | None:
        """Resolve a name to its pinned artifact version, or None."""
        conn = self._get_connection()
        try:
            effective_tenant = tenant if tenant is not None else ""
            cursor = conn.execute(
                """
                SELECT n.artifact_id, n.version
                FROM artifact_names n
                WHERE n.name = ? AND n.tenant = ?
                """,
                (name, effective_tenant),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            return self.get_artifact(row["artifact_id"], row["version"])
        finally:
            conn.close()

    def get_name(
        self,
        name: str,
        tenant: str | None = None,
    ) -> ArtifactName | None:
        """Get name pointer metadata, or None if not found."""
        conn = self._get_connection()
        try:
            effective_tenant = tenant if tenant is not None else ""
            cursor = conn.execute(
                """
                SELECT name, artifact_id, version, updated_at, tenant
                FROM artifact_names
                WHERE name = ? AND tenant = ?
                """,
                (name, effective_tenant),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            return _name_from_row(row)
        finally:
            conn.close()

    def delete_name(
        self,
        name: str,
        tenant: str | None = None,
    ) -> bool:
        """Delete a name pointer; return whether it existed."""
        conn = self._get_connection()
        try:
            effective_tenant = tenant if tenant is not None else ""
            # The audit's key (SQLite's write lock) before the read, so the deletion is
            # audited from what it deleted.
            self._dialect.begin_write(conn, _AUDIT_KEY)
            cursor = conn.execute(
                "SELECT artifact_id, version FROM artifact_names WHERE name = ? AND tenant = ?",
                (name, effective_tenant),
            )
            previous = cursor.fetchone()
            cursor = conn.execute(
                "DELETE FROM artifact_names WHERE name = ? AND tenant = ?",
                (name, effective_tenant),
            )
            if cursor.rowcount > 0:
                self._audit_in_connection(
                    conn,
                    action="name_delete",
                    name=name,
                    from_artifact_id=previous["artifact_id"] if previous else None,
                    from_version=previous["version"] if previous else None,
                    tenant=tenant,
                )
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()

    def list_all_names(self) -> list[ArtifactName]:
        """List name pointers across all tenants, for maintenance and the CLI.

        Request-serving code should use :meth:`list_names` with the caller's tenant.
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT name, artifact_id, version, updated_at, tenant
                FROM artifact_names
                ORDER BY name
                """
            )
            return [_name_from_row(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    # --- Publications (opt-in public read grants), then registry: aliases, tags, audit ---

    @staticmethod
    def _publication_from_row(row, token: str = "") -> Publication:
        """``token`` is the raw token when the caller has it; the row holds only its hash."""
        return Publication(
            token=token,
            id=row["token"],
            artifact_id=row["artifact_id"],
            version=row["version"],
            tenant=row["tenant"] or "",
            title=row["title"],
            published_at=row["published_at"],
            published_by=row["published_by"],
            content_sha256=row["content_sha256"],
            revoked_at=row["revoked_at"],
            authors=_json_entries(row["authors"]),
            external_ids=_json_entries(row["external_ids"]),
        )

    def content_digest(self, artifact_id: str, version: int) -> str | None:
        """The artifact's recorded digest, computing and recording it if absent.

        Older rows are filled on demand rather than by a migration that reads every
        blob. ``None`` when there is no blob.
        """
        artifact = self.get_artifact(artifact_id, version)
        if artifact is None:
            return None
        if artifact.content_sha256:
            return artifact.content_sha256

        digest = self.blob_digest(artifact_id, version)
        if digest is None:
            return None
        conn = self._get_connection()
        try:
            conn.execute(
                "UPDATE artifact_versions SET content_sha256 = ? "
                "WHERE id = ? AND version = ? AND content_sha256 IS NULL",
                (digest, artifact_id, version),
            )
            conn.commit()
        finally:
            conn.close()
        return digest

    def blob_digest(self, artifact_id: str, version: int, attempt: str | None = None) -> str | None:
        """SHA-256 of an artifact's bytes, streamed so memory stays bounded. ``None`` if no blob."""
        # Below open_blob_reader: hashing a version's bytes (finalize, verify)
        # is bookkeeping, not somebody using the result.
        return self._streamed_digest(*self._blob_key(artifact_id, version, attempt))

    def _streamed_digest(self, blob_id: str, version: int) -> str | None:
        """SHA-256 of the blob under one key, streamed; ``None`` if there is none."""
        reader_cm = self.blob_store.open_blob_reader(blob_id, version)
        if reader_cm is None:
            return None
        hasher = hashlib.sha256()
        with reader_cm as reader:
            while chunk := reader.read(1024 * 1024):
                hasher.update(chunk)
        return hasher.hexdigest()

    def publish_artifact(
        self,
        artifact_id: str,
        version: int,
        *,
        tenant: str | None = None,
        published_by: str | None = None,
        title: str | None = None,
        authors: list[dict[str, str]] | None = None,
        external_ids: list[dict[str, str]] | None = None,
    ) -> Publication:
        """Grant unauthenticated read access to one artifact version.

        Publishing the same version again returns the existing active grant, so one
        revocation always withdraws the artifact.

        Raises:
            ArtifactNotFoundError: The artifact does not exist or belongs to a tenant
                the caller cannot write in, as for :meth:`set_name`; one error for both.
            ValueError: The artifact is in another tenant the caller may still write in
                (a tenantless one, or ``_default`` for a tenantless caller), or is not
                readable.
        """
        effective_tenant = tenant if tenant is not None else ""
        conn = self._get_connection()
        try:
            # A row with no recorded digest (written before digests were) has its bytes
            # streamed for one before the sweep's key: a sweep waiting for the key, and
            # every hold writer queued behind it, would wait for the whole download.
            unrecorded = conn.execute(
                "SELECT 1 FROM artifact_versions v WHERE id = ? AND version = ? "
                f"AND {_in_tenant('tenant', not effective_tenant)} AND content_sha256 IS NULL "
                "AND NOT EXISTS (SELECT 1 FROM artifact_publications p WHERE "
                "p.artifact_id = v.id AND p.version = v.version AND p.revoked_at IS NULL)",
                (artifact_id, version, effective_tenant),
            ).fetchone()
            streamed: tuple[tuple[str, int], str | None] | None = None
            if unrecorded is not None:
                blob_key = self._resolve_blob_key(conn, artifact_id, version)[0]
                conn.commit()  # no transaction left open across the download
                streamed = (blob_key, self._streamed_digest(*blob_key))
            self._hold_off_sweeps(conn)
            # Locked, so the version cannot be swept or deleted under the new link.
            row = self._lock_target(conn, artifact_id, version, "state, tenant, content_sha256")
            # What naming hides, hidden as naming does; then publishing's own, stricter
            # rule, for a version the caller may already name: a link is one tenant's.
            row = self._require_writable_target(row, artifact_id, version, tenant)
            artifact_tenant = row["tenant"] or ""
            if artifact_tenant != effective_tenant:
                raise ValueError(
                    f"Artifact {artifact_id}@v={version} is in tenant {artifact_tenant!r}; "
                    "publish it from that tenant"
                )
            if row["state"] not in _RESULT_STATES:
                raise ValueError(
                    f"Artifact {artifact_id}@v={version} is not readable (state={row['state']})"
                )

            existing = conn.execute(
                "SELECT * FROM artifact_publications "
                "WHERE artifact_id = ? AND version = ? AND tenant = ? AND revoked_at IS NULL",
                (artifact_id, version, effective_tenant),
            ).fetchone()
            if existing is not None:
                return self._publication_from_row(existing)

            # The version's own digest, not a second computation: a publication disagreeing
            # with its artifact would be the more alarming answer. Resolved on this
            # connection: a second one would wait on, or be refused behind, the lock this
            # one holds. Streamed again under the lock only if the bytes moved meanwhile.
            digest = row["content_sha256"]
            if not digest:
                blob_key = self._resolve_blob_key(conn, artifact_id, version)[0]
                if streamed is not None and streamed[0] == blob_key:
                    digest = streamed[1]
                else:
                    digest = self._streamed_digest(*blob_key)
            token = secrets.token_urlsafe(32)
            publication = Publication(
                content_sha256=digest,
                token=token,
                id=publication_id(token),
                artifact_id=artifact_id,
                version=version,
                tenant=effective_tenant,
                title=title,
                published_at=time.time(),
                published_by=published_by,
                authors=_clean_entries(authors, ("name", "orcid", "affiliation")),
                external_ids=_clean_entries(external_ids, ("scheme", "value")),
            )
            cursor = conn.execute(
                "INSERT INTO artifact_publications "
                "(token, artifact_id, version, tenant, title, published_at, "
                "published_by, content_sha256, authors, external_ids) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (artifact_id, version, tenant) WHERE revoked_at IS NULL DO NOTHING",
                (
                    publication.id,
                    publication.artifact_id,
                    publication.version,
                    publication.tenant,
                    publication.title,
                    publication.published_at,
                    publication.published_by,
                    publication.content_sha256,
                    _json_or_none(publication.authors),
                    _json_or_none(publication.external_ids),
                ),
            )
            if cursor.rowcount == 0:
                # A concurrent publish of this version committed between the check and here. Start
                # over to return its grant; release this transaction first, as SQLite holds a lock.
                conn.rollback()
                return self.publish_artifact(
                    artifact_id,
                    version,
                    tenant=tenant,
                    published_by=published_by,
                    title=title,
                    authors=authors,
                    external_ids=external_ids,
                )
            # In the registry audit rather than a table of its own, so one
            # sequence orders publications and registry moves together and a
            # follower needs one cursor (``read_events``).
            self._audit_in_connection(
                conn,
                action="publish",
                artifact_id=artifact_id,
                to_version=version,
                key="token",
                value=publication.id,
                actor=published_by,
                tenant=effective_tenant,
            )
            conn.commit()
            return publication
        finally:
            conn.close()

    def get_publication(self, token: str) -> Publication | None:
        """Look up a publication by its raw token, revoked ones included.

        So the caller can answer "withdrawn" rather than "no such page". Never by
        id: this is what the public routes call, and an id is not a credential.
        """
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM artifact_publications WHERE token = ?", (publication_id(token),)
            ).fetchone()
            return self._publication_from_row(row, token) if row is not None else None
        finally:
            conn.close()

    def update_publication_credits(
        self,
        token: str,
        *,
        tenant: str | None = None,
        authors: list[dict[str, str]] | None = None,
        external_ids: list[dict[str, str]] | None = None,
        actor: str | None = None,
    ) -> Publication | None:
        """Set a publication's authors and external ids after the fact (audited as ``credit``).

        Never touches the artifact binding. ``None`` leaves a column alone; an empty
        list clears it. ``token`` is the raw token or the publication's id. Returns the
        updated publication, or ``None`` if it is unknown in this tenant.
        """
        effective_tenant = tenant if tenant is not None else ""
        key = publication_key(token)
        raw = "" if key == token else token
        assignments: list[str] = []
        params: list[SqlValue] = []
        if authors is not None:
            assignments.append("authors = ?")
            params.append(_json_or_none(_clean_entries(authors, ("name", "orcid", "affiliation"))))
        if external_ids is not None:
            assignments.append("external_ids = ?")
            params.append(_json_or_none(_clean_entries(external_ids, ("scheme", "value"))))

        conn = self._get_connection()
        try:
            if assignments:
                cursor = conn.execute(
                    f"UPDATE artifact_publications SET {', '.join(assignments)} "
                    "WHERE token = ? AND tenant = ?",
                    (*params, key, effective_tenant),
                )
                if cursor.rowcount == 0:
                    conn.commit()
                    return None
                bound = one(
                    conn.execute(
                        "SELECT artifact_id, version FROM artifact_publications "
                        "WHERE token = ? AND tenant = ?",
                        (key, effective_tenant),
                    )
                )
                self._audit_in_connection(
                    conn,
                    action="credit",
                    artifact_id=bound["artifact_id"],
                    to_version=bound["version"],
                    key="token",
                    value=key,
                    actor=actor,
                    tenant=effective_tenant,
                )
                conn.commit()
            row = conn.execute(
                "SELECT * FROM artifact_publications WHERE token = ? AND tenant = ?",
                (key, effective_tenant),
            ).fetchone()
            return self._publication_from_row(row, raw) if row is not None else None
        finally:
            conn.close()

    def revoke_publication(
        self, token: str, tenant: str | None = None, actor: str | None = None
    ) -> bool:
        """Withdraw a grant (audited), named by raw token or id.

        Returns False if it was unknown or already gone.
        """
        effective_tenant = tenant if tenant is not None else ""
        key = publication_key(token)
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT artifact_id, version FROM artifact_publications "
                "WHERE token = ? AND tenant = ?",
                (key, effective_tenant),
            ).fetchone()
            cursor = conn.execute(
                "UPDATE artifact_publications SET revoked_at = ? "
                "WHERE token = ? AND tenant = ? AND revoked_at IS NULL",
                (time.time(), key, effective_tenant),
            )
            # Only the call that actually withdrew it records it: a second
            # revoke of the same token changes nothing and is not an event.
            if cursor.rowcount == 0 or row is None:
                conn.commit()
                return False
            self._audit_in_connection(
                conn,
                action="withdraw",
                artifact_id=row["artifact_id"],
                to_version=row["version"],
                key="token",
                value=key,
                actor=actor,
                tenant=effective_tenant,
            )
            conn.commit()
            return True
        finally:
            conn.close()

    def list_publications(
        self,
        tenant: str | None = None,
        include_revoked: bool = False,
    ) -> list[Publication]:
        """Every grant in a tenant, newest first."""
        effective_tenant = tenant if tenant is not None else ""
        sql = "SELECT * FROM artifact_publications WHERE tenant = ?"
        if not include_revoked:
            sql += " AND revoked_at IS NULL"
        sql += " ORDER BY published_at DESC"
        conn = self._get_connection()
        try:
            rows = conn.execute(sql, (effective_tenant,)).fetchall()
            return [self._publication_from_row(row) for row in rows]
        finally:
            conn.close()

    def set_alias(
        self,
        name: str,
        alias: str,
        artifact_id: str,
        version: int,
        tenant: str | None = None,
        actor: str | None = None,
    ) -> bool:
        """Point ``name @ alias`` at an artifact version (audited).

        Returns False, writing nothing, when the alias already points there, so an
        idempotent promote cell does not fill the audit history.

        Raises:
            ArtifactNotFoundError: The artifact does not exist or belongs to a tenant
                the caller cannot write in; one error for both.
            ValueError: The artifact is not readable.
        """
        conn = self._get_connection()
        try:
            self._hold_off_sweeps(conn)
            # Aliases have no foreign key: without the lock a delete in between leaves one
            # pointing at nothing.
            self._lock_readable_target(conn, artifact_id, version, tenant)
            # Before the read: a move committed after it would be audited from the wrong
            # target.
            self._serialize_audit(conn)

            effective_tenant = tenant if tenant is not None else ""
            cursor = conn.execute(
                "SELECT artifact_id, version FROM artifact_aliases "
                "WHERE name = ? AND alias = ? AND tenant = ?",
                (name, alias, effective_tenant),
            )
            previous = cursor.fetchone()
            if (
                previous is not None
                and previous["artifact_id"] == artifact_id
                and previous["version"] == version
            ):
                return False  # Already points here: idempotent no-op
            self._move_alias(
                conn,
                name=name,
                alias=alias,
                artifact_id=artifact_id,
                version=version,
                previous=previous,
                tenant=tenant,
                actor=actor,
            )
            conn.commit()
            return True
        finally:
            conn.close()

    def _move_alias(
        self,
        conn: StoreConnection,
        *,
        name: str,
        alias: str,
        artifact_id: str,
        version: int,
        previous: StoreRow | None,
        tenant: str | None,
        actor: str | None,
    ) -> None:
        """Point ``name @ alias`` at the version on the caller's transaction, audited as a
        move from *previous* (its row before, if any)."""
        self._audit_in_connection(
            conn,
            action="alias_set",
            name=name,
            alias=alias,
            artifact_id=artifact_id,
            from_artifact_id=previous["artifact_id"] if previous else None,
            from_version=previous["version"] if previous else None,
            to_version=version,
            actor=actor,
            tenant=tenant,
        )
        conn.execute(
            """
            INSERT INTO artifact_aliases
                (name, alias, artifact_id, version, updated_at, tenant)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(tenant, name, alias) DO UPDATE SET
                artifact_id = excluded.artifact_id,
                version = excluded.version,
                updated_at = excluded.updated_at
            """,
            (name, alias, artifact_id, version, time.time(), tenant if tenant is not None else ""),
        )

    def resolve_alias(
        self,
        name: str,
        alias: str,
        tenant: str | None = None,
    ) -> ArtifactVersion | None:
        """Resolve ``name @ alias`` to its artifact version."""
        conn = self._get_connection()
        try:
            effective_tenant = tenant if tenant is not None else ""
            cursor = conn.execute(
                "SELECT artifact_id, version FROM artifact_aliases "
                "WHERE name = ? AND alias = ? AND tenant = ?",
                (name, alias, effective_tenant),
            )
            row = cursor.fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return self.get_artifact(row["artifact_id"], row["version"])

    def list_aliases(
        self,
        name: str | None = None,
        tenant: str | None = None,
    ) -> list[ArtifactAlias]:
        """List aliases for one name, or the whole store when name is None."""
        conn = self._get_connection()
        try:
            effective_tenant = tenant if tenant is not None else ""
            if name is not None:
                cursor = conn.execute(
                    "SELECT name, alias, artifact_id, version, updated_at, tenant "
                    "FROM artifact_aliases WHERE name = ? AND tenant = ? ORDER BY alias",
                    (name, effective_tenant),
                )
            else:
                cursor = conn.execute(
                    "SELECT name, alias, artifact_id, version, updated_at, tenant "
                    "FROM artifact_aliases WHERE tenant = ? ORDER BY name, alias",
                    (effective_tenant,),
                )
            return [_alias_from_row(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def list_all_aliases(self) -> list[ArtifactAlias]:
        """List aliases across ALL tenants (maintenance/CLI use)."""
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                "SELECT name, alias, artifact_id, version, updated_at, tenant "
                "FROM artifact_aliases ORDER BY name, alias"
            )
            return [_alias_from_row(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def delete_alias(
        self,
        name: str,
        alias: str,
        tenant: str | None = None,
        actor: str | None = None,
    ) -> bool:
        """Delete ``name @ alias`` (audited). Returns True if it existed."""
        conn = self._get_connection()
        try:
            effective_tenant = tenant if tenant is not None else ""
            # As in delete_name.
            self._dialect.begin_write(conn, _AUDIT_KEY)
            cursor = conn.execute(
                "SELECT artifact_id, version FROM artifact_aliases "
                "WHERE name = ? AND alias = ? AND tenant = ?",
                (name, alias, effective_tenant),
            )
            previous = cursor.fetchone()
            cursor = conn.execute(
                "DELETE FROM artifact_aliases WHERE name = ? AND alias = ? AND tenant = ?",
                (name, alias, effective_tenant),
            )
            if cursor.rowcount > 0:
                self._audit_in_connection(
                    conn,
                    action="alias_delete",
                    name=name,
                    alias=alias,
                    from_artifact_id=previous["artifact_id"] if previous else None,
                    from_version=previous["version"] if previous else None,
                    actor=actor,
                    tenant=tenant,
                )
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()

    def set_tag(
        self,
        artifact_id: str,
        version: int,
        key: str,
        value: str,
        tenant: str | None = None,
        actor: str | None = None,
    ) -> None:
        """Set a key/value tag on an artifact version (audited).

        Raises:
            ArtifactNotFoundError: The artifact does not exist or belongs to a tenant
                the caller cannot write in; one error for both.
            ValueError: The artifact is not readable.
        """
        conn = self._get_connection()
        try:
            # It locks a version row a sweep's claim locks: the sweep's key first.
            self._hold_off_sweeps(conn)
            self._lock_readable_target(conn, artifact_id, version, tenant)

            effective_tenant = tenant if tenant is not None else ""
            self._audit_in_connection(
                conn,
                action="tag_set",
                artifact_id=artifact_id,
                to_version=version,
                key=key,
                value=value,
                actor=actor,
                tenant=tenant,
            )
            conn.execute(
                """
                INSERT INTO artifact_tags
                    (artifact_id, version, key, value, updated_at, tenant)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant, artifact_id, version, key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (artifact_id, version, key, str(value), time.time(), effective_tenant),
            )
            conn.commit()
        finally:
            conn.close()

    def get_tags(
        self,
        artifact_id: str,
        version: int,
        tenant: str | None = None,
    ) -> dict[str, str]:
        """Return the tags on an artifact version as a dict."""
        conn = self._get_connection()
        try:
            effective_tenant = tenant if tenant is not None else ""
            cursor = conn.execute(
                "SELECT key, value FROM artifact_tags "
                "WHERE artifact_id = ? AND version = ? AND tenant = ? ORDER BY key",
                (artifact_id, version, effective_tenant),
            )
            return {row["key"]: row["value"] for row in cursor.fetchall()}
        finally:
            conn.close()

    def list_artifacts_by_tag(
        self,
        key: str,
        value: str,
        tenant: str | None = None,
    ) -> list[tuple[str, int]]:
        """Return ``(artifact_id, version)`` for every artifact tagged ``key=value``."""
        conn = self._get_connection()
        try:
            effective_tenant = tenant if tenant is not None else ""
            cursor = conn.execute(
                "SELECT artifact_id, version FROM artifact_tags "
                "WHERE key = ? AND value = ? AND tenant = ? ORDER BY artifact_id, version",
                (key, value, effective_tenant),
            )
            return [(row["artifact_id"], row["version"]) for row in cursor.fetchall()]
        finally:
            conn.close()

    def list_artifacts_with_tag_key(
        self,
        key: str,
        tenant: str | None = None,
    ) -> list[tuple[str, int, str]]:
        """Return ``(artifact_id, version, value)`` for every artifact with tag ``key``.

        One query for a whole notebook instead of one per cell, which matters over a
        remote store.
        """
        conn = self._get_connection()
        try:
            effective_tenant = tenant if tenant is not None else ""
            cursor = conn.execute(
                "SELECT artifact_id, version, value FROM artifact_tags "
                "WHERE key = ? AND tenant = ? ORDER BY artifact_id, version",
                (key, effective_tenant),
            )
            return [(r["artifact_id"], r["version"], r["value"]) for r in cursor.fetchall()]
        finally:
            conn.close()

    def delete_tag(
        self,
        artifact_id: str,
        version: int,
        key: str,
        tenant: str | None = None,
        actor: str | None = None,
    ) -> bool:
        """Delete one tag (audited). Returns True if it existed."""
        conn = self._get_connection()
        try:
            # It deletes a tag row a sweep's claim deletes, under the audit's lock, which
            # a tag writer holding a version row waits for: the sweep's key first.
            self._hold_off_sweeps(conn)
            effective_tenant = tenant if tenant is not None else ""
            self._serialize_audit(conn)
            cursor = conn.execute(
                "DELETE FROM artifact_tags "
                "WHERE artifact_id = ? AND version = ? AND key = ? AND tenant = ?",
                (artifact_id, version, key, effective_tenant),
            )
            if cursor.rowcount > 0:
                self._audit_in_connection(
                    conn,
                    action="tag_delete",
                    artifact_id=artifact_id,
                    from_version=version,
                    key=key,
                    actor=actor,
                    tenant=tenant,
                )
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()

    def read_audit(
        self,
        name: str | None = None,
        artifact_id: str | None = None,
        limit: int = 100,
        tenant: str | AllTenants | None = ALL_TENANTS,
    ) -> list[AuditEntry]:
        """Read registry audit entries, newest first; filters are ANDed.

        ``tenant`` defaults to ``ALL_TENANTS`` for the CLI and admin views.
        Request-serving routes must pass the caller's tenant (``None`` for the
        default tenant).
        """
        conn = self._get_connection()
        try:
            query = (
                "SELECT seq, at, actor, action, name, alias, artifact_id, "
                "from_artifact_id, from_version, to_version, key, value, tenant "
                "FROM registry_audit"
            )
            clauses: list[str] = []
            params: list[SqlValue] = []
            if name is not None:
                clauses.append("name = ?")
                params.append(name)
            if artifact_id is not None:
                clauses.append("artifact_id = ?")
                params.append(artifact_id)
            if tenant is not ALL_TENANTS:
                clauses.append("tenant = ?")
                params.append(tenant if tenant is not None else "")
            if clauses:
                query += " WHERE " + " AND ".join(clauses)
            query += " ORDER BY seq DESC LIMIT ?"
            params.append(limit)
            cursor = conn.execute(query, params)
            return [cast(AuditEntry, dict(row)) for row in cursor.fetchall()]
        finally:
            conn.close()

    def read_events(
        self,
        since: int = 0,
        limit: int = 100,
        tenant: str | AllTenants | None = ALL_TENANTS,
    ) -> list[AuditEntry]:
        """Audit entries after ``since``, oldest first, for a follower.

        A follower pages by passing the last ``seq`` it saw; ``tenant`` scopes as in
        :meth:`read_audit`.
        """
        conn = self._get_connection()
        try:
            query = (
                "SELECT seq, at, actor, action, name, alias, artifact_id, "
                "from_artifact_id, from_version, to_version, key, value, tenant "
                "FROM registry_audit WHERE seq > ?"
            )
            params: list[SqlValue] = [since]
            if tenant is not ALL_TENANTS:
                query += " AND tenant = ?"
                params.append(tenant if tenant is not None else "")
            query += " ORDER BY seq ASC LIMIT ?"
            params.append(limit)
            return [cast(AuditEntry, dict(row)) for row in conn.execute(query, params).fetchall()]
        finally:
            conn.close()

    def request_alias_change(
        self,
        name: str,
        alias: str,
        action: str,
        artifact_id: str | None = None,
        version: int | None = None,
        tenant: str | None = None,
        actor: str | None = None,
    ) -> bool:
        """Queue a protected-alias change for approval (audited).

        ``action`` is ``"set"`` (needs artifact_id and version, validated like
        :meth:`set_alias`) or ``"delete"``. A new request replaces the alias's pending
        one. Returns False when the alias already points at the requested target.
        """
        if action not in ("set", "delete"):
            raise ValueError(f"Unknown alias change action: {action!r}")
        conn = self._get_connection()
        try:
            self._hold_off_sweeps(conn)
            if action == "set":
                if artifact_id is None or version is None:
                    raise ValueError("alias 'set' request requires artifact_id and version")
                self._lock_readable_target(conn, artifact_id, version, tenant)

            effective_tenant = tenant if tenant is not None else ""
            if action == "set":
                # The audit lock before the read, as set_alias takes it: a move committed
                # after the read would be audited before the request it decided.
                self._serialize_audit(conn)
                cursor = conn.execute(
                    "SELECT artifact_id, version FROM artifact_aliases "
                    "WHERE name = ? AND alias = ? AND tenant = ?",
                    (name, alias, effective_tenant),
                )
                current = cursor.fetchone()
                if (
                    current is not None
                    and current["artifact_id"] == artifact_id
                    and current["version"] == version
                ):
                    return False  # Already the live pointer: nothing to approve
            self._audit_in_connection(
                conn,
                action=f"alias_request_{action}",
                name=name,
                alias=alias,
                artifact_id=artifact_id,
                to_version=version,
                actor=actor,
                tenant=tenant,
            )
            conn.execute(
                """
                INSERT INTO registry_pending
                    (name, alias, action, artifact_id, version,
                     requested_by, requested_at, tenant)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant, name, alias) DO UPDATE SET
                    action = excluded.action,
                    artifact_id = excluded.artifact_id,
                    version = excluded.version,
                    requested_by = excluded.requested_by,
                    requested_at = excluded.requested_at
                """,
                (name, alias, action, artifact_id, version, actor, time.time(), effective_tenant),
            )
            conn.commit()
            return True
        finally:
            conn.close()

    def list_pending_changes(self, tenant: str | None = None) -> list[PendingChange]:
        """List alias changes awaiting approval (oldest first)."""
        conn = self._get_connection()
        try:
            effective_tenant = tenant if tenant is not None else ""
            cursor = conn.execute(
                "SELECT name, alias, action, artifact_id, version, "
                "requested_by, requested_at, tenant FROM registry_pending "
                "WHERE tenant = ? ORDER BY requested_at",
                (effective_tenant,),
            )
            return [cast(PendingChange, dict(row)) for row in cursor.fetchall()]
        finally:
            conn.close()

    def approve_alias_change(
        self,
        name: str,
        alias: str,
        tenant: str | None = None,
        actor: str | None = None,
        require_distinct_approver: bool = False,
        *,
        reviewed: AliasChange | None = None,
    ) -> AliasChange:
        """Apply a pending alias change (audited with the approver as actor) and return it.

        ``require_distinct_approver`` forbids the requester approving their own change.
        ``reviewed`` is the change the approver read (from :meth:`list_pending_changes`):
        a request that replaced it since is not applied in its stead.

        Raises:
            ValueError: If no change is pending for ``name @ alias``, it is not
                ``reviewed``, the target is no longer available, or the approver is the
                requester under ``require_distinct_approver``.
        """
        conn = self._get_connection()
        try:
            self._hold_off_sweeps(conn)
            effective_tenant = tenant if tenant is not None else ""
            # Lock before reading, or a reject or newer request committed in between is
            # consumed while the stale change read here is applied.
            self._dialect.begin_write(conn, _AUDIT_KEY)
            cursor = conn.execute(
                "SELECT name, alias, action, artifact_id, version, requested_by, "
                "requested_at, tenant "
                "FROM registry_pending WHERE name = ? AND alias = ? AND tenant = ?",
                (name, alias, effective_tenant),
            )
            pending = cursor.fetchone()
            if pending is None:
                raise ValueError(f"No pending change for alias '{name}@{alias}'")
            if reviewed is not None and not _is_change(dict(pending), reviewed):
                conn.rollback()
                raise ValueError(_replaced(name, alias, dict(pending)))
            entry = cast(AliasChange, {field: pending[field] for field in _CHANGE_FIELDS})

            if require_distinct_approver and actor is not None and entry["requested_by"] == actor:
                conn.rollback()
                raise ValueError(
                    "Separation of duty: the approver must differ from the "
                    f"requester ('{actor}' both requested and approved "
                    f"'{name}@{alias}')"
                )

            # Everything below shares ONE transaction: pending-delete, the
            # approval audit, the alias move itself, and its move audit. A
            # crash can't consume the approval without applying the move,
            # and a failed validation leaves the pending entry intact for
            # an explicit reject.
            if entry["action"] == "set":
                cursor = conn.execute(
                    "SELECT state FROM artifact_versions WHERE id = ? AND version = ?",
                    (entry["artifact_id"], entry["version"]),
                )
                target = cursor.fetchone()
                if target is None or target["state"] not in _RESULT_STATES:
                    conn.rollback()
                    state = target["state"] if target else "deleted"
                    raise ValueError(
                        f"Pending target {entry['artifact_id']}@v={entry['version']} is "
                        f"no longer available (state={state}); reject the pending "
                        "change or submit a new request"
                    )

            conn.execute(
                "DELETE FROM registry_pending WHERE name = ? AND alias = ? AND tenant = ?",
                (name, alias, effective_tenant),
            )
            self._audit_in_connection(
                conn,
                action="alias_approved",
                name=name,
                alias=alias,
                artifact_id=entry["artifact_id"],
                to_version=entry["version"],
                actor=actor,
                tenant=tenant,
            )

            cursor = conn.execute(
                "SELECT artifact_id, version FROM artifact_aliases "
                "WHERE name = ? AND alias = ? AND tenant = ?",
                (name, alias, effective_tenant),
            )
            previous = cursor.fetchone()
            if entry["action"] == "set":
                assert entry["artifact_id"] is not None and entry["version"] is not None
                self._move_alias(
                    conn,
                    name=name,
                    alias=alias,
                    artifact_id=entry["artifact_id"],
                    version=entry["version"],
                    previous=previous,
                    tenant=tenant,
                    actor=actor,
                )
            else:
                if previous is not None:
                    self._audit_in_connection(
                        conn,
                        action="alias_delete",
                        name=name,
                        alias=alias,
                        from_artifact_id=previous["artifact_id"],
                        from_version=previous["version"],
                        actor=actor,
                        tenant=tenant,
                    )
                conn.execute(
                    "DELETE FROM artifact_aliases WHERE name = ? AND alias = ? AND tenant = ?",
                    (name, alias, effective_tenant),
                )

            conn.commit()
            return entry
        finally:
            conn.close()

    def reject_alias_change(
        self,
        name: str,
        alias: str,
        tenant: str | None = None,
        actor: str | None = None,
        *,
        reviewed: AliasChange | None = None,
    ) -> AliasChange:
        """Discard a pending alias change (audited).

        ``reviewed`` is the change the rejecter read: a request that replaced it since
        is not discarded unseen.

        Raises:
            ValueError: If no change is pending for ``name @ alias``, or it is not
                ``reviewed``.
        """
        conn = self._get_connection()
        try:
            effective_tenant = tenant if tenant is not None else ""
            # Lock before reading, so an approve cannot apply the change rejected here.
            self._dialect.begin_write(conn, _AUDIT_KEY)
            cursor = conn.execute(
                "SELECT name, alias, action, artifact_id, version, requested_by, "
                "requested_at, tenant "
                "FROM registry_pending WHERE name = ? AND alias = ? AND tenant = ?",
                (name, alias, effective_tenant),
            )
            pending = cursor.fetchone()
            if pending is None:
                raise ValueError(f"No pending change for alias '{name}@{alias}'")
            if reviewed is not None and not _is_change(dict(pending), reviewed):
                conn.rollback()
                raise ValueError(_replaced(name, alias, dict(pending)))
            conn.execute(
                "DELETE FROM registry_pending WHERE name = ? AND alias = ? AND tenant = ?",
                (name, alias, effective_tenant),
            )
            self._audit_in_connection(
                conn,
                action="alias_rejected",
                name=name,
                alias=alias,
                artifact_id=pending["artifact_id"],
                to_version=pending["version"],
                actor=actor,
                tenant=tenant,
            )
            conn.commit()
            return cast(AliasChange, {field: pending[field] for field in _CHANGE_FIELDS})
        finally:
            conn.close()

    def list_names(self, tenant: str | None = None) -> list[ArtifactName]:
        """List name pointers, filtered by tenant when given."""
        conn = self._get_connection()
        try:
            effective_tenant = tenant if tenant is not None else ""
            cursor = conn.execute(
                """
                SELECT name, artifact_id, version, updated_at, tenant
                FROM artifact_names
                WHERE tenant = ?
                ORDER BY name
                """,
                (effective_tenant,),
            )
            return [_name_from_row(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def get_name_status(self, name: str, tenant: str | None = None) -> NameStatus | None:
        """Get a named artifact's metadata and recorded ``input_versions``, or None.

        The caller compares ``input_versions`` against current versions for staleness.
        """
        name_info = self.get_name(name, tenant=tenant)
        if name_info is None:
            return None

        artifact = self.get_artifact(name_info.artifact_id, name_info.version)
        if artifact is None:
            return None

        input_versions: dict[str, str] = {}
        if artifact.input_versions:
            input_versions = json.loads(artifact.input_versions)

        return NameStatus(
            name=name,
            artifact_uri=uris.artifact_uri(artifact.id, artifact.version),
            artifact_id=artifact.id,
            version=artifact.version,
            state=artifact.state,
            updated_at=name_info.updated_at,
            input_versions=input_versions,
        )

    # --- Lineage and dependency queries ---

    def ancestor_transform_specs(
        self, artifact: ArtifactVersion, *, max_depth: int
    ) -> list[str] | None:
        """The stored ``transform_spec`` of every version *artifact* was computed from.

        Follows the recorded input edges (``_ancestor_of``) one query per level, across
        tenants. Versions no longer in the store are skipped. ``None`` when ancestors
        remain past ``max_depth`` levels.
        """

        def edges(input_versions: str | None) -> list[tuple[str, int]]:
            if not input_versions:
                return []
            return [
                ancestor
                for uri, recorded in json.loads(input_versions).items()
                if (ancestor := _ancestor_of(uri, recorded)) is not None
            ]

        seen = {(artifact.id, artifact.version)}
        level = edges(artifact.input_versions)
        specs: list[str] = []
        if not level:
            return specs
        conn = self._get_connection()
        try:
            for _ in range(max_depth):
                pending = [node for node in dict.fromkeys(level) if node not in seen]
                if not pending:
                    return specs
                seen.update(pending)
                level = []
                for start in range(0, len(pending), 250):
                    batch = pending[start : start + 250]
                    where = " OR ".join("(id = ? AND version = ?)" for _ in batch)
                    for row in conn.execute(
                        "SELECT transform_spec, input_versions FROM artifact_versions "
                        f"WHERE {where}",
                        [value for node in batch for value in node],
                    ).fetchall():
                        if row["transform_spec"]:
                            specs.append(row["transform_spec"])
                        level.extend(edges(row["input_versions"]))
            if any(node not in seen for node in level):
                return None
            return specs
        finally:
            conn.close()

    def find_dependents(
        self,
        artifact_id: str,
        version: int,
        tenant: str | AllTenants | None = ALL_TENANTS,
    ) -> list[tuple[ArtifactVersion, str]]:
        """Find artifacts whose ``input_versions`` reference this artifact version.

        Returns ``(ArtifactVersion, input_version_string)`` pairs. ``tenant``
        defaults to every tenant, as :meth:`read_audit` does; request-serving
        callers pass the caller's tenant (``None`` for the default tenant).
        """
        # Inputs are recorded as "artifact_id@v=N" or as the full URI.
        quoted = (f'"{artifact_id}@v={version}"', f'"{uris.artifact_uri(artifact_id, version)}"')
        search_pattern, uri_pattern = (_like_literal(text) for text in quoted)

        conn = self._get_connection()
        try:
            if tenant is not ALL_TENANTS:
                cursor = conn.execute(
                    f"""
                    SELECT {_VERSION_COLUMNS}
                    FROM artifact_versions
                    WHERE state = 'ready'
                      AND tenant = ?
                      AND (input_versions LIKE ? ESCAPE '\\' OR input_versions LIKE ? ESCAPE '\\')
                    ORDER BY created_at DESC
                    """,
                    (
                        tenant if tenant is not None else "",
                        f"%{search_pattern}%",
                        f"%{uri_pattern}%",
                    ),
                )
            else:
                cursor = conn.execute(
                    f"""
                    SELECT {_VERSION_COLUMNS}
                    FROM artifact_versions
                    WHERE state = 'ready'
                      AND (input_versions LIKE ? ESCAPE '\\' OR input_versions LIKE ? ESCAPE '\\')
                    ORDER BY created_at DESC
                    """,
                    (f"%{search_pattern}%", f"%{uri_pattern}%"),
                )

            results = []
            for row in cursor.fetchall():
                # LIKE folds ASCII case on SQLite: "A@v=1" is no input of "a@v=1".
                if not any(text in row["input_versions"] for text in quoted):
                    continue
                artifact = _version_from_row(row)

                input_version_used = f"{artifact_id}@v={version}"
                exact_uri = uris.artifact_uri(artifact_id, version)
                # Match the exact dependency entry instead of substring prefixes.
                for uri, ver in json.loads(row["input_versions"]).items():
                    if uri == exact_uri or ver == input_version_used or ver == exact_uri:
                        input_version_used = ver
                        break

                results.append((artifact, input_version_used))

            return results
        finally:
            conn.close()

    def list_name_reads(
        self, tenant: str | AllTenants | None = ALL_TENANTS
    ) -> list[tuple[str | None, str, str]]:
        """Return ``(tenant, artifact_id, reference)`` for each ready artifact that read a name.

        ``reference`` is what follows the name-URI prefix in its inputs, e.g.
        ``taxi/model@champion``. The returned tenant is ``None`` for the default tenant.
        ``tenant`` defaults to every tenant, as :meth:`read_audit` does; ``None`` is
        the default tenant.
        """
        prefix = uris.name_uri_prefix()
        query = (
            "SELECT id, tenant, input_versions FROM artifact_versions "
            "WHERE state = 'ready' AND input_versions LIKE ?"
        )
        params: tuple[SqlValue, ...] = (f"%{prefix}%",)
        if tenant is not ALL_TENANTS:
            query += " AND tenant = ?"
            params += (tenant if tenant is not None else "",)
        conn = self._get_connection()
        try:
            rows = conn.execute(query + " ORDER BY id", params).fetchall()
        finally:
            conn.close()
        reads: list[tuple[str | None, str, str]] = []
        for row in rows:
            for uri in json.loads(row["input_versions"]):
                if uri.startswith(prefix):
                    reads.append((row["tenant"] or None, row["id"], uri[len(prefix) :]))
        return reads

    def get_name_for_artifact(
        self,
        artifact_id: str,
        version: int,
        tenant: str | None = None,
    ) -> str | None:
        """Get a name pointing at this artifact version, or None."""
        # '' not NULL for personal mode: SQLite NULL != NULL in unique constraints.
        effective_tenant = tenant if tenant is not None else ""
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT name FROM artifact_names
                WHERE artifact_id = ? AND version = ? AND tenant = ?
                """,
                (artifact_id, version, effective_tenant),
            )
            row = cursor.fetchone()
            return row["name"] if row else None
        finally:
            conn.close()

    # --- Lifecycle management ---

    # ORDER BY can't be parameterized, so only whitelisted columns keep it injection-safe.
    _SORT_COLUMNS = {"created_at": "created_at", "byte_size": "byte_size", "row_count": "row_count"}

    def list_artifacts(
        self,
        limit: int = 100,
        offset: int = 0,
        state: str | None = None,
        name_prefix: str | None = None,
        tenant: str | None = None,
        since: float | None = None,
        sort: str = "created_at",
        order: str = "desc",
        exclude_id_prefix: str | None = None,
    ) -> list[ArtifactVersion]:
        """List artifacts with optional filtering, paging and sorting.

        ``tenant`` also includes legacy tenantless artifacts. ``name_prefix`` filters
        by name. ``since`` is an epoch timestamp. ``sort`` is ``created_at``,
        ``byte_size`` or ``row_count`` (anything else means ``created_at``).
        ``exclude_id_prefix`` leaves out every version whose id starts with it, such as
        a consumer's bookkeeping rows, before the page is cut; ``""`` leaves out nothing.
        Both prefixes compare exactly, case included, on every backend.
        """
        sort_col = self._SORT_COLUMNS.get(sort, "created_at")
        order_sql = "ASC" if str(order).lower() == "asc" else "DESC"
        conn = self._get_connection()
        try:
            if name_prefix is not None:
                query = f"""
                    SELECT DISTINCT {_VERSION_COLUMNS_AV}
                    FROM artifact_versions av
                    INNER JOIN artifact_names an
                        ON av.id = an.artifact_id AND av.version = an.version
                    WHERE {_starts_with("an.name")}
                """
                params: list[SqlValue] = [name_prefix, name_prefix]

                if tenant is not None:
                    query += f" AND {_in_tenant('av.tenant', True)}"
                    params.append(tenant)
                    query += f" AND {_in_tenant('an.tenant', True)}"
                    params.append(tenant)

                if state is not None:
                    query += " AND av.state = ?"
                    params.append(state)

                if since is not None:
                    query += " AND av.created_at >= ?"
                    params.append(since)

                if exclude_id_prefix:
                    query += f" AND NOT {_starts_with('av.id')}"
                    params.extend([exclude_id_prefix, exclude_id_prefix])

                query += f" ORDER BY av.{sort_col} {order_sql} LIMIT ? OFFSET ?"
                params.extend([limit, offset])
            else:
                query = f"""
                    SELECT {_VERSION_COLUMNS}
                    FROM artifact_versions
                """
                params = []

                conditions: list[str] = []
                if tenant is not None:
                    conditions.append(_in_tenant("tenant", True))
                    params.append(tenant)
                if state is not None:
                    conditions.append("state = ?")
                    params.append(state)
                if since is not None:
                    conditions.append("created_at >= ?")
                    params.append(since)
                if exclude_id_prefix:
                    conditions.append(f"NOT {_starts_with('id')}")
                    params.extend([exclude_id_prefix, exclude_id_prefix])

                if conditions:
                    query += " WHERE " + " AND ".join(conditions)

                query += f" ORDER BY {sort_col} {order_sql} LIMIT ? OFFSET ?"
                params.extend([limit, offset])

            cursor = conn.execute(query, params)
            return [_version_from_row(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def delete_artifact(self, artifact_id: str, version: int, tenant: str | None = None) -> bool:
        """Delete an artifact version, its blob, and every name, alias and tag pointing at it.

        Each name and alias it removes is audited (``name_delete``, ``alias_delete``)
        from this version, whose id the rows also carry. With ``tenant`` the
        artifact must belong to that tenant or be tenantless. Returns False if it does
        not exist or belongs to another tenant. A version that reads these bytes
        through ``superseded_by`` gets a copy of its own first. Bytes another version
        also reads (``blob_of``) stay for it: they go with the last version reading them,
        decided once this delete is committed (``_drop_unread``).

        An explicit delete beats lineage and requirements: unlike a sweep, it does not
        ask whether a named, published or held version descends from this one or
        requires it. Such a dependent keeps its row, its lineage walk then finds a
        hole, and :meth:`requirements_met` reads False for a requirer. A caller that
        must not break its descendants checks :meth:`find_dependents` first.

        Raises:
            ValueError: If the version is published, held by a retention root, or the
                target of a pending alias change; a hold is a promise to restore it, and
                a pending change one to review it, so each is released first,
                deliberately.
        """
        ref = f"{artifact_id}@v={version}"
        # Each pointer's copy, by the attempt it is under; any the delete leaves unused go.
        copies: dict[tuple[str, int], str] = {}
        used: set[tuple[str, int]] = set()
        # The keys this version stored or read bytes under, which may now be unread.
        unread: list[tuple[str, int]] = []
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                "SELECT tenant, blob_attempt, blob_of, superseded_by FROM artifact_versions "
                "WHERE id = ? AND version = ?",
                (artifact_id, version),
            )
            row = cursor.fetchone()
            if row is None:
                return False
            if tenant is not None:
                artifact_tenant = row["tenant"] if row["tenant"] else None
                if not self._can_assign_name_for_tenant(artifact_tenant, tenant):
                    return False
            own_blob = _own_blob_key(artifact_id, version, row["blob_attempt"])
            if row["blob_of"]:
                own_blob = _split_ref(row["blob_of"])
            # Every version reading these bytes through superseded_by gets its own copy
            # first, held or not: a sweep never parts a pointer from its bytes either, and
            # an alias, a name or an id's current value may be the pointer. Copied before
            # the lock, which on SQLite would stall every writer for the copy.
            for pointer in conn.execute(
                "SELECT id, version FROM artifact_versions WHERE superseded_by = ?", (ref,)
            ).fetchall():
                key = (pointer["id"], pointer["version"])
                copies[key] = self._reclaim_blob(own_blob, ref, *key)
            # Lock order is version rows, then the audit lock, then name rows: a cache hit
            # naming this version holds its row and then waits for the audit lock, so
            # taking the audit lock first here deadlocked against it on Postgres. This row
            # first: a duplicate's finalize locks it before pointing at it, so the pointers
            # and holds read below are all there will be. Not during a sweep batch: its
            # claim locks a group's rows in its own order, and a canonical and its
            # pointers are one group. A version coming to read its bytes (_lock_sharing)
            # waits for it, and then finds it gone.
            self._hold_off_sweeps(conn)
            locked = conn.execute(
                "UPDATE artifact_versions SET last_used_at = last_used_at "
                "WHERE id = ? AND version = ?",
                (artifact_id, version),
            ).rowcount
            if not locked:
                conn.rollback()
                return False
            # A published version is cited by a link somebody else holds, and the
            # link would answer for nothing once the version goes. Withdraw the
            # publication first, deliberately, and then it can go.
            published = conn.execute(
                "SELECT token FROM artifact_publications "
                "WHERE artifact_id = ? AND version = ? AND revoked_at IS NULL",
                (artifact_id, version),
            ).fetchone()
            if published is not None:
                raise ValueError(
                    f"{artifact_id}@v={version} is published (publication id "
                    f"{published['token']}); revoke the publication before deleting it"
                )
            root = conn.execute(
                "SELECT kind, holder FROM retention_roots WHERE artifact_id = ? AND version = ? "
                "ORDER BY created_at LIMIT 1",
                (artifact_id, version),
            ).fetchone()
            if root is not None:
                raise ValueError(
                    f"{artifact_id}@v={version} is held ({root['kind']} {root['holder']}); "
                    "release the hold before deleting it"
                )
            # Else an approval moves the alias to what the reviewer never saw: a version
            # built later under this number, or none.
            pending = conn.execute(
                "SELECT name, alias FROM registry_pending "
                "WHERE artifact_id = ? AND version = ? AND action = 'set' "
                "ORDER BY name, alias LIMIT 1",
                (artifact_id, version),
            ).fetchone()
            if pending is not None:
                raise ValueError(
                    f"{artifact_id}@v={version} is the target of a pending change to "
                    f"{pending['name']}@{pending['alias']}; reject it before deleting it"
                )
            held_pointers = conn.execute(
                "SELECT id, version FROM artifact_versions WHERE superseded_by = ?", (ref,)
            ).fetchall()
            for pointer in held_pointers:
                key = (pointer["id"], pointer["version"])
                if key not in copies:
                    # Pointed here since the copy above: rare, so copied under the lock.
                    copies[key] = self._reclaim_blob(own_blob, ref, *key)
            for row_id, row_version in sorted((p["id"], p["version"]) for p in held_pointers):
                conn.execute(
                    "UPDATE artifact_versions SET last_used_at = last_used_at "
                    "WHERE id = ? AND version = ?",
                    (row_id, row_version),
                )
            # Before the first name write, so the lock is never awaited while holding a name row.
            self._serialize_audit(conn)
            for pointer in held_pointers:
                key = (pointer["id"], pointer["version"])
                conn.execute(
                    "UPDATE artifact_versions SET superseded_by = NULL, blob_attempt = ? "
                    "WHERE id = ? AND version = ? AND superseded_by = ?",
                    (copies[key], *key, ref),
                )
            # Past this point the delete is committed to; the blob cleanup
            # below the finally runs only for rows that actually existed.

            # Name and alias deletions are audited, from this version, so a pointer
            # vanishing with its target stays reconstructible. Read
            # under the audit lock and this row's lock: no name or alias can move onto
            # the version meanwhile.
            cursor = conn.execute(
                "SELECT name, tenant FROM artifact_names WHERE artifact_id = ? AND version = ?",
                (artifact_id, version),
            )
            for row in cursor.fetchall():
                self._audit_in_connection(
                    conn,
                    action="name_delete",
                    name=row["name"],
                    artifact_id=artifact_id,
                    from_artifact_id=artifact_id,
                    from_version=version,
                    tenant=row["tenant"] if row["tenant"] else None,
                )
            conn.execute(
                "DELETE FROM artifact_names WHERE artifact_id = ? AND version = ?",
                (artifact_id, version),
            )

            cursor = conn.execute(
                "SELECT name, alias, tenant FROM artifact_aliases "
                "WHERE artifact_id = ? AND version = ?",
                (artifact_id, version),
            )
            for row in cursor.fetchall():
                self._audit_in_connection(
                    conn,
                    action="alias_delete",
                    name=row["name"],
                    alias=row["alias"],
                    # As before, so read_audit(artifact_id=...) finds the removal.
                    artifact_id=artifact_id,
                    from_artifact_id=artifact_id,
                    from_version=version,
                    tenant=row["tenant"] if row["tenant"] else None,
                )
            conn.execute(
                "DELETE FROM artifact_aliases WHERE artifact_id = ? AND version = ?",
                (artifact_id, version),
            )
            # Tags and builds, through the same helper garbage_collect uses so
            # the two paths cannot drift on what a version has to shed first.
            self._delete_versions_children(conn, [(artifact_id, version)])

            # Which key the bytes are under is on the row about to go.
            gone = one(
                conn.execute(
                    "SELECT blob_attempt, blob_of, superseded_by FROM artifact_versions "
                    "WHERE id = ? AND version = ?",
                    (artifact_id, version),
                )
            )
            own = _own_blob_key(artifact_id, version, gone["blob_attempt"])

            conn.execute(
                "DELETE FROM artifact_versions WHERE id = ? AND version = ?",
                (artifact_id, version),
            )
            # Its own key, which holds nothing when it read another's (a pointer's, or one
            # whose finalize deleted it), and the key it read: each goes unless still read.
            unread.append(own)
            if gone["blob_of"]:
                unread.append(_split_ref(gone["blob_of"]))
            self._raise_high_water(conn, [(artifact_id, version)])
            conn.commit()
            used = {(p["id"], p["version"]) for p in held_pointers}
        finally:
            conn.close()
            unread.extend(
                (attempt_blob_id(pointer_id, attempt), pointer_version)
                for (pointer_id, pointer_version), attempt in copies.items()
                if (pointer_id, pointer_version) not in used
            )
            # After the metadata is durably gone, and outside the connection: remote
            # deletes would park a pooled slot for their round trips.
            if unread:
                self._drop_unread(unread)
        return True

    @staticmethod
    def _raise_high_water(conn: StoreConnection, keys: Collection[tuple[str, int]]) -> None:
        """Record *keys*' versions as deleted, on the transaction that deletes them, so
        ``_next_version`` never hands their numbers out again."""
        tops: dict[str, int] = {}
        for artifact_id, version in keys:
            tops[artifact_id] = max(version, tops.get(artifact_id, version))
        for artifact_id, version in sorted(tops.items()):
            conn.execute(
                "INSERT INTO artifact_high_water (id, version) VALUES (?, ?) "
                "ON CONFLICT (id) DO UPDATE SET version = CASE "
                "WHEN excluded.version > artifact_high_water.version THEN excluded.version "
                "ELSE artifact_high_water.version END",
                (artifact_id, version),
            )

    def _delete_versions_children(
        self, conn: StoreConnection, keys: Collection[tuple[str, int]]
    ) -> None:
        """Remove the rows that reference *keys*' versions, before the versions themselves.

        Tags have no foreign key; build rows cascade because a build of a deleted
        artifact describes nothing, and with a build its console chunks. Its attempts
        stay, the attempt sweep's only record of the bytes an unpromoted attempt wrote
        (``settled_attempts`` lists those of a build gone), and so do its releases. The
        build tables belong to the build store and may not exist.
        """
        builds = self._dialect.schema_exists(conn, "artifact_builds")
        chunks = builds and self._dialect.schema_exists(conn, "build_console_chunks")
        for chunk in _chunks(sorted(keys)):
            rows, params = _key_rows(chunk)
            conn.execute(
                f"DELETE FROM artifact_tags WHERE (artifact_id, version) IN ({rows})", params
            )
            conn.execute(
                f"DELETE FROM retention_roots WHERE (artifact_id, version) IN ({rows})", params
            )
            # Their own requirements go with them; an edge pointing at one stays, so the
            # version that required it reads as missing one (``requirements_met``).
            conn.execute(
                f"DELETE FROM retention_edges WHERE (from_artifact_id, from_version) IN ({rows})",
                params,
            )
            if chunks:
                conn.execute(
                    "DELETE FROM build_console_chunks WHERE build_id IN (SELECT build_id "
                    f"FROM artifact_builds WHERE (artifact_id, version) IN ({rows}))",
                    params,
                )
            if builds:
                conn.execute(
                    f"DELETE FROM artifact_builds WHERE (artifact_id, version) IN ({rows})",
                    params,
                )

    def _holds(self, conn: StoreConnection, *, current_values: bool = True) -> _Holds:
        """Every root that holds a version, and every edge a hold follows.

        Roots: names and aliases; pending alias changes; publications (revoked ones
        too) and retention roots; running builds; and with ``current_values`` the
        current value of every caller-named id, which a walk may leave out. A held
        version holds what it requires. Deliberately not tenant-scoped:
        over-protecting is free, and proving chains never cross tenants is not.
        """
        roots_sql = " UNION ".join(
            [
                f"SELECT artifact_id, version FROM {table}" + (f" WHERE {where}" if where else "")
                for table, where in _HOLD_SOURCES
            ]
            + ["SELECT id AS artifact_id, version FROM artifact_versions WHERE state = 'building'"]
        )
        roots = [(row["artifact_id"], row["version"]) for row in conn.execute(roots_sql)]
        current = (
            {
                (row["artifact_id"], row["version"])
                for row in conn.execute(
                    "SELECT id AS artifact_id, MAX(version) AS version "
                    "FROM artifact_versions WHERE minted = 0 "
                    "AND state IN ('ready', 'superseded') GROUP BY id"
                )
            }
            if current_values
            else set()
        )
        # One read of every recorded edge, walked in memory: a notebook store
        # has a root per cell output, and a query per node would be the sweep.
        inputs: dict[tuple[str, int], str] = {
            (row["id"], row["version"]): row["input_versions"]
            for row in conn.execute(
                "SELECT id, version, input_versions FROM artifact_versions "
                "WHERE input_versions IS NOT NULL"
            ).fetchall()
        }
        # A version a duplicate build overtook reads its canonical's bytes, so whatever
        # holds it holds those.
        canonical: dict[tuple[str, int], tuple[str, int]] = {
            (row["id"], row["version"]): _split_ref(row["superseded_by"])
            for row in conn.execute(
                "SELECT id, version, superseded_by FROM artifact_versions "
                "WHERE superseded_by IS NOT NULL"
            ).fetchall()
        }
        # What a version requires beside its inputs: a folder's files, a checkpoint's parts.
        required: dict[tuple[str, int], list[tuple[str, int]]] = {}
        for row in conn.execute(
            "SELECT from_artifact_id, from_version, to_artifact_id, to_version FROM retention_edges"
        ).fetchall():
            required.setdefault((row["from_artifact_id"], row["from_version"]), []).append(
                (row["to_artifact_id"], row["to_version"])
            )
        return _Holds(roots, current, inputs, canonical, required)

    @staticmethod
    def _required_versions(
        conn: StoreConnection,
    ) -> dict[tuple[str, int], set[tuple[str, int]]]:
        """Each version that requires something, with the versions it requires.

        Only versions of the requirer's own tenant count: a reader takes another tenant's
        as missing. A requirement that is gone is left out; one in any state counts, as
        the claim's ``_needed_outside`` counts it, or a failed one the selection takes
        the claim keeps, pass after pass.
        """
        required: dict[tuple[str, int], set[tuple[str, int]]] = {}
        for row in conn.execute(
            """
            SELECT e.from_artifact_id, e.from_version, e.to_artifact_id, e.to_version
            FROM retention_edges e
            JOIN artifact_versions t
              ON t.id = e.to_artifact_id AND t.version = e.to_version
            WHERE COALESCE(t.tenant, '') = e.tenant
            """
        ).fetchall():
            required.setdefault((row["from_artifact_id"], row["from_version"]), set()).add(
                (row["to_artifact_id"], row["to_version"])
            )
        return required

    def requirements_met(self, version: ArtifactVersion) -> bool:
        """Whether every version *version* requires is stored as its tenant's.

        ``True`` for a version requiring nothing; ``False`` for a folder whose file is
        gone, from which no reader rebuilds a folder.
        """
        conn = self._get_connection()
        try:
            missing = conn.execute(
                """
                SELECT 1 FROM retention_edges e
                WHERE e.from_artifact_id = ? AND e.from_version = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM artifact_versions t
                      WHERE t.id = e.to_artifact_id AND t.version = e.to_version
                        AND t.state IN ('ready', 'superseded')
                        AND COALESCE(t.tenant, '') = ?
                  )
                LIMIT 1
                """,
                (version.id, version.version, version.tenant or ""),
            ).fetchone()
        finally:
            conn.close()
        return missing is None

    def retire_ready(self, artifact_id: str, version: int, tenant: str | None = None) -> None:
        """Supersede a ready version of *tenant* (or a tenantless one), so it is no longer
        its provenance's answer.

        It stays readable by id and version, and retention takes it like any other.

        Raises:
            ArtifactNotFoundError: If the version does not exist or *tenant* may not write it.
        """
        conn = self._get_connection()
        try:
            # It locks a version row a sweep's claim locks: the sweep's key first.
            self._hold_off_sweeps(conn)
            row = conn.execute(
                "SELECT tenant FROM artifact_versions WHERE id = ? AND version = ?",
                (artifact_id, version),
            ).fetchone()
            row = self._require_writable_target(row, artifact_id, version, tenant)
            conn.execute(
                "UPDATE artifact_versions SET state = 'superseded' "
                "WHERE id = ? AND version = ? AND state = 'ready'",
                (artifact_id, version),
            )
            conn.commit()
        finally:
            conn.close()

    def retain(
        self,
        artifact_id: str,
        version: int,
        *,
        kind: str,
        holder: str,
        tenant: str | None = None,
        created_by: str | None = None,
    ) -> RetentionRoot:
        """Hold a version, its chain and what it requires against garbage collection.

        *kind* says what the holder is (``pin``); *holder* which one (a pin's reason).
        Idempotent per tenant and holder: holding again refreshes who and when, and
        two tenants holding one shared version under one holder hold a root each.

        Raises:
            ArtifactNotFoundError: The version does not exist or belongs to another
                tenant; one error for both.
            ValueError: *kind* or *holder* is empty.
        """
        kind = kind.strip()
        holder = holder.strip()
        if not kind or not holder:
            raise ValueError("a retention root needs a kind and a holder")
        conn = self._get_connection()
        try:
            self._hold_off_sweeps(conn)
            # Locked, so a sweep's claim or a delete cannot take the version with the root.
            row = self._lock_target(conn, artifact_id, version, "tenant")
            if row is None or (tenant is not None and (row["tenant"] or "") not in (tenant, "")):
                raise ArtifactNotFoundError(f"Artifact {artifact_id}@v={version} not found")
            # A root held without a tenant is the version's tenant's, so that tenant can
            # release and list it.
            effective_tenant = tenant if tenant is not None else (row["tenant"] or "")
            created_at = time.time()
            conn.execute(
                "INSERT INTO retention_roots "
                "(tenant, kind, holder, artifact_id, version, created_at, created_by) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                f"ON CONFLICT ({_ROOTS_KEY}) DO UPDATE SET "
                "created_by = excluded.created_by, created_at = excluded.created_at",
                (effective_tenant, kind, holder, artifact_id, version, created_at, created_by),
            )
            conn.commit()
            return {
                "artifact_id": artifact_id,
                "version": version,
                "kind": kind,
                "holder": holder,
                "tenant": effective_tenant,
                "created_by": created_by,
                "created_at": created_at,
            }
        finally:
            conn.close()

    def release(
        self,
        artifact_id: str,
        version: int,
        *,
        kind: str,
        holder: str,
        tenant: str | None = None,
    ) -> bool:
        """Let go of one hold. Returns False if there was no such root."""
        sql = (
            "DELETE FROM retention_roots "
            "WHERE artifact_id = ? AND version = ? AND kind = ? AND holder = ?"
        )
        params: list[SqlValue] = [artifact_id, version, kind, holder]
        if tenant is not None:
            sql += " AND tenant = ?"
            params.append(tenant)
        conn = self._get_connection()
        try:
            cursor = conn.execute(sql, params)
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()

    def retention_roots(
        self,
        artifact_id: str | None = None,
        version: int | None = None,
        *,
        kind: str | None = None,
        tenant: str | None = None,
    ) -> list[RetentionRoot]:
        """Roots, oldest first, optionally for one version, one kind and one tenant."""
        clauses: list[str] = []
        params: list[SqlValue] = []
        for column, value in (
            ("artifact_id", artifact_id),
            ("version", version),
            ("kind", kind),
            ("tenant", tenant),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        sql = (
            "SELECT artifact_id, version, kind, holder, tenant, created_by, created_at "
            "FROM retention_roots"
        )
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at ASC"
        conn = self._get_connection()
        try:
            return [cast(RetentionRoot, dict(row)) for row in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def garbage_collect(
        self,
        *,
        max_idle_days: float | None = None,
        max_bytes: int | None = None,
        keep_superseded: int | None = None,
        min_idle_seconds: float = 0.0,
        tenant: str | None = None,
        include_tenantless: bool = False,
        collect_latest: bool = False,
        collectable: Collection[tuple[str, int]] = (),
        exempt: Callable[[str], bool] | None = None,
        spare: Collection[tuple[str, int]] = (),
        dry_run: bool = False,
    ) -> GcResult:
        """Collect the versions nothing needs, least recently used first.

        A candidate has no name or alias, is not in any protected chain
        (``_holds``), is not ``building``, is not the current value of a
        caller-named id (unless ``collect_latest``), and was last used (or created) at
        least ``min_idle_seconds`` ago.

        Collected: candidates idle beyond ``max_idle_days``; when over ``max_bytes``,
        the least recently used down to 80% of it; with ``keep_superseded``, each id's
        candidates past that many earlier ready/superseded versions (failed ones, and
        ones the sweep takes anyway, never count); and the ``collectable`` versions,
        which the caller knows nothing needs though each may be its id's current value.
        One the sweep keeps anyway (the idle floor, a hold, the gap rule) still holds its
        inputs, as a current value does, and so does the version an id is left
        resolving to when its collectable current value goes. Versions that need each
        other gone first (one reading or requiring a lower version of its own id) go
        together or not at all. With none of the four set nothing is collected. A version of an
        id ``exempt`` accepts goes only as ``collectable``, and a version in ``spare``
        never goes (nor its inputs, if it is a current value). An id never loses its
        highest version while keeping a lower one, and a number it frees is never
        handed out again. A folder file goes only with every manifest of its tenant naming it,
        and the cap evicts a folder whole, at its newest member's use. Byte totals count a
        blob key once, and the cap evicts the versions reading one key together or none.

        ``tenant`` limits the sweep, and the ``max_bytes`` measure, to that tenant;
        ``include_tenantless`` adds the legacy tenantless rows every tenant shares.
        Holds are walked over the whole store either way. Returns ``deleted_count``,
        ``deleted_bytes`` (of the blobs deleted; a dry run's, of those it would free),
        ``store_bytes`` before the pass and, with ``dry_run``, the chosen versions under
        ``collected``. Two more say why a store stays over ``max_bytes``, in the same
        measure (a key's bytes once, within ``tenant``), filled on every pass as the
        selection saw the store:

        - ``current_bytes``: the versions no policy may take: the current values unless
          ``collect_latest``, the ``spare`` ones, and every version a hold reaches
          (names, aliases, publications, roots, running builds, and what each requires
          or reads).
        - ``recent_bytes``: the versions only the ``min_idle_seconds`` floor kept (an
          ``exempt`` id's aside, which only ``collectable`` takes), and what those keep
          by the sweep's rules: a pointer its canonical, a manifest its files, a lower
          version its id's top, a reader its key's other readers; keys
          ``current_bytes`` counts aside.

        The two count disjoint keys of versions that stay, so ``current_bytes +
        recent_bytes <= store_bytes - deleted_bytes``. The rest is read only by
        versions neither counts: an ``exempt`` id's, an id's failed top version (spared
        as its current value, held by nothing), an id's top above a version a hold
        keeps, what those keep, a version used since the selection (a real pass), and
        versions no policy chose (with no cap), and versions the cap took that its gap,
        pointer, folder or shared-key rules kept back, which it passes over to take the
        next. So a pass leaving the store over
        ``max_bytes`` with ``current_bytes`` at or under it has ``recent_bytes > 0``
        unless versions of those kinds stay.
        """
        now = time.time()
        # The keys of versions whose delete committed, batch by batch.
        collected: list[tuple[str, int]] = []
        conn = self._get_connection()
        try:
            used = "COALESCE(av.last_used_at, av.created_at)"
            # A version reading its canonical's bytes through superseded_by holds none.
            query = f"""
                SELECT av.id, av.version, av.state, av.blob_attempt, av.superseded_by,
                       av.blob_of, {_blob_key_sql("av")} AS blob_key,
                       CASE WHEN av.superseded_by IS NULL THEN av.byte_size ELSE 0 END AS byte_size,
                       {used} AS used
                FROM artifact_versions av
                LEFT JOIN artifact_names an ON av.id = an.artifact_id AND av.version = an.version
                LEFT JOIN artifact_aliases aa ON av.id = aa.artifact_id AND av.version = aa.version
                WHERE an.name IS NULL
                  AND aa.alias IS NULL
                  AND av.state IN ('ready', 'superseded', 'failed')
            """
            # Without the current-value rule below, for the ``collectable`` versions.
            any_value = query
            if not collect_latest:
                # The current value of a caller-named id is spared by two rules. The version
                # ``get_latest_version`` resolves (newest ready or superseded) is spared, since a
                # rebuild's building or failed row can outrank it in MAX(version) while it is still
                # what readers get. MAX(version) is spared too. A minted id has no current value.
                query += """
                  AND (
                      av.minted = 1
                      OR (
                          av.version < (
                              SELECT MAX(latest.version)
                              FROM artifact_versions latest
                              WHERE latest.id = av.id
                          )
                          AND NOT (
                              av.state IN ('ready', 'superseded')
                              AND NOT EXISTS (
                                  SELECT 1 FROM artifact_versions newer
                                  WHERE newer.id = av.id
                                    AND newer.state IN ('ready', 'superseded')
                                    AND newer.version > av.version
                              )
                          )
                      )
                  )
                """
            # The recorded last use can trail the real one by up to
            # _USE_RESOLUTION_SECONDS, so a floor honours that lag too.
            floor = min_idle_seconds + _USE_RESOLUTION_SECONDS if min_idle_seconds else 0.0
            idle_since = now - floor
            params: list[float | str] = []
            filters = ""
            if tenant is not None:
                filters += f" AND {_in_tenant('av.tenant', include_tenantless)}"
                params.append(tenant)
            # Least recently used first; the version breaks ties, so a sweep
            # facing an id whose versions share a timestamp takes the oldest.
            filters += f" ORDER BY {used} ASC, av.id ASC, av.version ASC"

            # An exempt id's versions go only as ``collectable``, which ``any_rows`` offers.
            # The floor applied here, not in SQL: what it keeps is ``recent_bytes``.
            rows: list[StoreRow] = []
            recent: list[StoreRow] = []
            for row in conn.execute(query + filters, params).fetchall():
                if not (exempt and exempt(row["id"])):
                    (rows if row["used"] <= idle_since else recent).append(row)
            wanted = set(collectable)
            any_rows: list[StoreRow] = []
            if wanted:
                for row in conn.execute(any_value + filters, params).fetchall():
                    if row["used"] <= idle_since:
                        any_rows.append(row)
                    elif (row["id"], row["version"]) in wanted:
                        recent.append(row)
            # Measured over what the sweep may collect: a tenant's cap is on
            # its own share, or one tenant's sweep would empty its cache while
            # the others kept the store over the cap.
            # Each key's bytes once, however many versions read them.
            in_scope = ""
            size_params: list[str] = []
            if tenant is not None:
                in_scope = f" WHERE {_in_tenant('av.tenant', include_tenantless)}"
                size_params.append(tenant)
            size_sql = f"""
                SELECT av.id, av.version, {_blob_key_sql("av")} AS blob_key, av.byte_size,
                       av.superseded_by
                FROM artifact_versions av{in_scope}
            """
            # Each version's key, each key's bytes (the store's, and what stays), and each
            # id's top version, which the gap rule keeps while a lower one stays.
            key_of: dict[tuple[str, int], str] = {}
            key_bytes: dict[str, int] = {}
            tops: dict[str, int] = {}
            for row in conn.execute(size_sql, size_params).fetchall():
                tops[row["id"]] = max(row["version"], tops.get(row["id"], 0))
                if row["superseded_by"]:
                    continue  # a pointer stores nothing
                key_of[(row["id"], row["version"])] = row["blob_key"]
                size = row["byte_size"] or 0
                key_bytes[row["blob_key"]] = max(size, key_bytes.get(row["blob_key"], 0))
            store_bytes = sum(key_bytes.values())
            # The versions reading each blob key more than one reads, so the cap counts a
            # key's bytes freed only once every one of them goes.
            shared = self._shared_keys(conn)

            def freed(
                picked: Mapping[tuple[str, int], StoreRow],
                going: Collection[tuple[str, int]] | None = None,
            ) -> list[tuple[str, int]]:
                """Each blob key of *picked* whose every reader is in *going* (*picked*,
                by default), with its bytes."""
                within = picked if going is None else going
                sizes: dict[str, int] = {}
                for key, row in picked.items():
                    if row["superseded_by"] or row["blob_key"] in sizes:
                        continue
                    if all(reader in within for reader in shared.get(row["blob_key"], (key,))):
                        sizes[row["blob_key"]] = row["byte_size"] or 0
                return list(sizes.items())

            # A folder's files are versions of their own, which its manifest requires. A
            # manifest kept while a file it names goes is a broken folder, and a
            # by-provenance hit until it goes too.
            folders = self._required_versions(conn)
            namers: dict[tuple[str, int], set[tuple[str, int]]] = {}
            for manifest, files in folders.items():
                for named in files:
                    namers.setdefault(named, set()).add(manifest)

            def split(picked: dict[tuple[str, int], StoreRow]) -> set[tuple[str, int]]:
                """The files in *picked* that a manifest not in it names."""
                return {key for key in picked if any(m not in picked for m in namers.get(key, ()))}

            target = int(max_bytes * _EVICT_TO_FRACTION) if max_bytes is not None else 0
            # What the cap alone took in the last selection: worth taking only while every
            # version reading its bytes goes too.
            by_cap: set[tuple[str, int]] = set()

            def select(protected: set[tuple[str, int]]) -> dict[tuple[str, int], StoreRow]:
                """What the sweep takes while *protected* stays.

                The cap counts what it takes before the gap, pointer, folder and shared-key
                rules keep some of it back. One kept back is passed over and the cap goes on
                to the next, or a store stays over its cap pass after pass. Each round passes
                over more, so this ends.
                """
                passed_over: set[tuple[str, int]] = set()
                while True:
                    chosen, capped = pick(protected, passed_over)
                    kept_back = capped - chosen.keys() - passed_over
                    left = store_bytes - sum(size for _, size in freed(chosen))
                    if not kept_back or left <= target:
                        by_cap.clear()
                        by_cap.update(capped & chosen.keys())
                        return chosen
                    passed_over |= kept_back

            def pick(
                protected: set[tuple[str, int]], passed_over: set[tuple[str, int]]
            ) -> tuple[dict[tuple[str, int], StoreRow], set[tuple[str, int]]]:
                """One round of :func:`select`: what it takes, and what of that the cap
                chose, offering the cap nothing in *passed_over*."""
                candidates = [row for row in rows if (row["id"], row["version"]) not in protected]
                if wanted:
                    missing = wanted - {(row["id"], row["version"]) for row in candidates}
                    current = [
                        row
                        for row in any_rows
                        if (row["id"], row["version"]) in missing
                        and (row["id"], row["version"]) not in protected
                    ]
                    candidates = sorted(
                        candidates + current, key=lambda r: (r["used"], r["id"], r["version"])
                    )
                chosen: dict[tuple[str, int], StoreRow] = {
                    (row["id"], row["version"]): row
                    for row in candidates
                    if (row["id"], row["version"]) in wanted
                }
                if max_idle_days is not None:
                    idle_before = now - max_idle_days * 86400
                    for row in candidates:
                        if row["used"] < idle_before:
                            chosen[(row["id"], row["version"])] = row
                for key in split(chosen):
                    del chosen[key]
                # What the cap takes: of these, a key's readers go together or not at all.
                capped: set[tuple[str, int]] = set()
                if max_bytes is not None and store_bytes > max_bytes:
                    gone = dict(freed(chosen))
                    remaining = store_bytes - sum(gone.values())
                    by_key = {(row["id"], row["version"]): row for row in candidates}
                    for row in candidates:
                        if remaining <= target:
                            break
                        key = (row["id"], row["version"])
                        if key in chosen or key in passed_over:
                            continue
                        unit = self._folder_unit(key, row["used"], folders, namers, by_key, chosen)
                        capped.update((unit or set()) - chosen.keys())
                        for member in unit or ():
                            chosen[member] = by_key[member]
                        # A key is freed by the unit taking the last version reading it.
                        for blob_key, size in freed({m: chosen[m] for m in unit or ()}, chosen):
                            if blob_key not in gone:
                                gone[blob_key] = size
                                remaining -= size

                if keep_superseded is not None:
                    kept: dict[str, int] = {}
                    for row in sorted(candidates, key=lambda r: (r["id"], -r["version"])):
                        key = (row["id"], row["version"])
                        # One going anyway (a collectable current value) is no version kept.
                        if key in chosen:
                            continue
                        if row["state"] != "failed" and kept.get(row["id"], 0) < keep_superseded:
                            kept[row["id"]] = kept.get(row["id"], 0) + 1
                            continue
                        chosen[key] = row

                chosen = self._with_their_pointers(conn, chosen, candidates, holds.canonical)
                # The gap and pointer rules can keep a manifest, whose files stay with it, or
                # one reader of a key the cap takes, whose other readers then stay too: taken
                # alone they free nothing, and the next sweep would take them again.
                held: set[tuple[str, int]] = set()
                while broken := split(chosen) | {
                    key
                    for key in capped & chosen.keys()
                    if not shared.get(chosen[key]["blob_key"], {key}) <= chosen.keys()
                }:
                    held |= broken
                    chosen = self._with_their_pointers(
                        conn,
                        {key: row for key, row in chosen.items() if key not in held},
                        [row for row in candidates if (row["id"], row["version"]) not in held],
                        holds.canonical,
                    )
                return chosen, capped

            # A collectable version stops being a root only once the sweep takes it: one
            # the floor, a hold or the gap rule keeps is still a current value, which holds
            # its inputs. Only a kept current value adds a root, so only one is worth another
            # pass; each releases fewer, so this ends, usually one pass later. One given up
            # is not offered again, though a later pass might let it go: that only takes
            # less, and the next sweep takes the rest.
            spared = set(spare)
            holds = self._holds(conn, current_values=not collect_latest)
            released = set(wanted)
            tracked = {key[0] for key in released & holds.current}
            results = self._results_of(conn, tracked)

            def left_current(going: Collection[tuple[str, int]]) -> set[tuple[str, int]]:
                """The version each collectable current value going leaves current: its
                id's newest ready or superseded version that stays."""
                exposed = set()
                for artifact_id, numbers in results.items():
                    if (artifact_id, numbers[0]) in going:
                        stays = next((v for v in numbers if (artifact_id, v) not in going), None)
                        if stays is not None:
                            exposed.add((artifact_id, stays))
                return exposed

            exposed: set[tuple[str, int]] = set()
            while True:
                protected = holds.reachable(released, exposed) | spared
                chosen = select(protected)
                kept = released.difference(chosen)
                released -= kept
                more = left_current(chosen) - exposed
                exposed |= more
                if not kept & holds.current and not more:
                    break

            # What stays held, as the selection saw it; and what stays for the floor: each
            # version it kept, and what those keep by the sweep's own rules (a pointer its
            # canonical, a manifest its files, a lower version its id's top, a reader its
            # key's other readers).
            current_keys = {key_of[key] for key in protected if key in key_of}
            kept_recently: set[tuple[str, int]] = set()
            pending = [(row["id"], row["version"]) for row in recent]
            while pending:
                node = pending.pop()
                if node in kept_recently or node in protected or node in chosen:
                    continue
                kept_recently.add(node)
                if node in holds.canonical:
                    pending.append(holds.canonical[node])
                pending += folders.get(node, ())
                if tops.get(node[0], 0) > node[1]:
                    pending.append((node[0], tops[node[0]]))
                if node in key_of:
                    pending += shared.get(key_of[node], ())
            recent_keys = {key_of[key] for key in kept_recently if key in key_of}
            current_bytes = sum(key_bytes[key] for key in current_keys)
            recent_bytes = sum(key_bytes[key] for key in recent_keys - current_keys)

            if dry_run:
                return {
                    "deleted_count": len(chosen),
                    "deleted_bytes": sum(size for _, size in freed(chosen)),
                    "store_bytes": store_bytes,
                    "current_bytes": current_bytes,
                    "recent_bytes": recent_bytes,
                    "dry_run": True,
                    "collected": [
                        {
                            "artifact_id": r["id"],
                            "version": r["version"],
                            "byte_size": r["byte_size"] or 0,
                            "last_used_at": r["used"],
                        }
                        for r in chosen.values()
                    ],
                }

            deleted_count = 0
            deleted_bytes = 0

            # Metadata first, then blobs, as ``delete_artifact`` does. The reverse order can leave
            # 'ready' rows whose blob is gone after a crash or a raising backend, a corrupt store;
            # losing a blob whose row is gone only wastes bytes.
            pending: list[tuple[str, int]] = []
            # The batch's deleted versions, whose high water it writes last, just before
            # its commit: a group's claim then never waits for a row lock while the batch
            # holds an id's high water, which a delete writes after its rows.
            taken: list[tuple[str, int]] = []
            # Each key a taken version stored or read bytes under, with the bytes it frees
            # once no version reads it (none for a key that held nothing).
            sizes: dict[tuple[str, int], int] = {}
            # Pointers before their canonicals, so a canonical goes only once nothing reads it;
            # folder files after their manifests, so a file goes only once its folders did;
            # an id's lower versions before its top, which goes only once they did. A failed
            # file is in no folder, but the claim below still sees its manifest's edge. The
            # edges as the selection read them: an order only, as each claim checks them again.
            edges = [(key, to) for key, required in holds.required.items() for to in required]
            reads = [(key, read) for key in chosen for read in holds.read_by(key)]
            groups = _deletion_order(chosen, edges, reads)
            stayed: set[tuple[str, int]] = set()

            def guarded() -> set[tuple[str, int]]:
                """What stays held: a collectable value that stayed is a current value
                again, and a version left current by one going is one too."""
                going = chosen.keys() - stayed
                return holds.reachable(released - stayed, left_current(going)) | spared

            def stay(*keys: tuple[str, int]) -> None:
                """*keys* stay; their inputs are held from the next row on, not only from
                the next batch, when that changes what is held: a collectable value is a
                current value again, or another version is left current."""
                nonlocal protected
                left = left_current(chosen.keys() - stayed)
                stayed.update(keys)
                if any(key in released and key in holds.current for key in keys) or (
                    left != left_current(chosen.keys() - stayed)
                ):
                    protected = guarded()

            def _read_by_one_staying(blob_key: str | None) -> bool:
                """Whether a version reading *blob_key* stays: one made since the
                selection, one that stayed, or one held since (the key's owner too)."""
                if blob_key is None:
                    return False
                everyone = readers.get(blob_key, set()) | shared.get(blob_key, set())
                return any(r not in chosen or r in stayed or r in protected for r in everyone)

            in_batch = 0
            batch_began = 0.0
            readers: dict[str, set[tuple[str, int]]] = {}
            for group in groups:
                # Committed in batches: one transaction over a large sweep holds SQLite's write
                # lock long enough to stall every writer behind it. A group is never split, so
                # a long one (every version of an id reading the one before) holds it longer.
                # By time too: every writer that can create a hold waits for a batch, and
                # on Postgres a claim is several round trips, so a thousand of them held
                # those writers off for seconds.
                if (
                    not in_batch
                    or in_batch >= _GC_DELETE_BATCH
                    or time.monotonic() - batch_began >= _GC_BATCH_SECONDS
                ):
                    if in_batch:
                        self._raise_high_water(conn, taken)
                        taken.clear()
                        conn.commit()
                        collected.extend(pending)
                        pending.clear()
                        if self._dialect.name == "sqlite":
                            # A waiting writer polls the lock (up to every 100 ms) rather than
                            # queueing, so it only gets in if the lock stays free that long.
                            time.sleep(_GC_BATCH_PAUSE_SECONDS)
                    # Reachability again, under the write lock, per batch: a hold landing on
                    # a reader since the selection (a name, a pin) keeps the reader's inputs.
                    # None lands during the batch: on Postgres every writer that can create
                    # one waits for the sweep's key (_hold_off_sweeps).
                    self._dialect.begin_write(conn, _SWEEP_KEY)
                    holds = self._holds(conn, current_values=not collect_latest)
                    results = self._results_of(conn, tracked)
                    protected = guarded()
                    # A version made ready since the selection may read the bytes the cap
                    # takes, which then free nothing; none comes to read them in a batch.
                    readers = self._readers_of(
                        conn, {key_of[key] for key in by_cap if key in key_of}
                    )
                    # After the re-read: one that alone outlasted the cap would leave a
                    # batch of one group, and a re-read per group.
                    batch_began = time.monotonic()
                    in_batch = 0
                in_batch += len(group)
                if any(
                    key in by_cap and _read_by_one_staying(key_of.get(key))
                    for key in ((row["id"], row["version"]) for row in group)
                ):
                    logger.info(
                        "garbage_collect: keeping %s, read by a version that stays.",
                        ", ".join(f"{row['id']}@v={row['version']}" for row in group),
                    )
                    stay(*((row["id"], row["version"]) for row in group))
                    continue
                claimed = self._take(conn, group, protected, stayed, namers)
                if claimed is None:
                    stay(*((row["id"], row["version"]) for row in group))
                    continue
                # From the rows as claimed: a delete since the selection may have given a
                # pointer a copy of its own.
                for row in claimed:
                    own = _own_blob_key(row["id"], row["version"], row["blob_attempt"])
                    # A pointer's or a reader's own key holds nothing, or what its finalize left.
                    reads = row["superseded_by"] or row["blob_of"]
                    sizes[own] = 0 if reads else row["byte_size"] or 0
                    pending.append(own)
                    if row["blob_of"]:
                        read = _split_ref(row["blob_of"])
                        sizes[read] = row["byte_size"] or 0
                        pending.append(read)
                    taken.append((row["id"], row["version"]))
                    deleted_count += 1

            self._raise_high_water(conn, taken)
            conn.commit()
            # Only rows whose delete committed lose their bytes.
            collected.extend(pending)
        except Exception:
            conn.close()
            # The batches that committed left no row to find their bytes by again: they go
            # now or never. Best effort, so the sweep's own error is the one raised.
            if collected:
                try:
                    self._drop_unread(collected)
                except Exception:
                    logger.exception(
                        "garbage_collect: the bytes of %d committed deletes stay orphaned",
                        len(collected),
                    )
            raise
        finally:
            conn.close()

        removed = self.blob_store.remove_stale_temp_files(_ABANDONED_WRITE_SECONDS)
        if removed:
            logger.info("garbage_collect: removed %d temp file(s) of abandoned writes", removed)

        # Best-effort blob cleanup after the metadata is durably gone; a failure only orphans
        # bytes. A key goes once no version reads it, each looked at once however many of
        # its readers went. Outside the connection scope: thousands of remote deletes at
        # 50-200ms each would hold a pooled connection for minutes.
        if collected:
            deleted_bytes = sum(sizes[key] for key in self._drop_unread(collected))

        return {
            "deleted_count": deleted_count,
            "deleted_bytes": deleted_bytes,
            "store_bytes": store_bytes,
            "current_bytes": current_bytes,
            "recent_bytes": recent_bytes,
            "dry_run": False,
        }

    @staticmethod
    def _readers_of(
        conn: StoreConnection, keys: Collection[str]
    ) -> dict[str, set[tuple[str, int]]]:
        """The versions reading each of *keys* through ``blob_of``, now."""
        readers: dict[str, set[tuple[str, int]]] = {}
        for chunk in _chunks(sorted(keys)):
            marks = ", ".join("?" for _ in chunk)
            for row in conn.execute(
                f"SELECT id, version, blob_of FROM artifact_versions WHERE blob_of IN ({marks})",
                list(chunk),
            ).fetchall():
                readers.setdefault(row["blob_of"], set()).add((row["id"], row["version"]))
        return readers

    @staticmethod
    def _shared_keys(conn: StoreConnection) -> dict[str, set[tuple[str, int]]]:
        """Each blob key some version reads through ``blob_of``, with every version whose
        bytes are under it: those, and the one that stored them there, unless it went."""
        shared: dict[str, set[tuple[str, int]]] = {}
        for row in conn.execute(
            "SELECT id, version, blob_of FROM artifact_versions WHERE blob_of IS NOT NULL"
        ).fetchall():
            shared.setdefault(row["blob_of"], set()).add((row["id"], row["version"]))
        # Each key's owner by its primary key: the id itself, or the one an attempt's names.
        owners: set[tuple[str, int]] = set()
        for blob_key in shared:
            blob_id, version = _split_ref(blob_key)
            owners.add((blob_id, version))
            if suffix := _ATTEMPT_SUFFIX.search(blob_id):
                owners.add((blob_id[: suffix.start()], version))
        for chunk in _chunks(sorted(owners)):
            rows, params = _key_rows(chunk)
            for row in conn.execute(
                "SELECT id, version, blob_attempt FROM artifact_versions "
                f"WHERE (id, version) IN ({rows}) AND blob_of IS NULL AND superseded_by IS NULL",
                params,
            ).fetchall():
                own = _key_ref(_own_blob_key(row["id"], row["version"], row["blob_attempt"]))
                if own in shared:
                    shared[own].add((row["id"], row["version"]))
        return shared

    def _hold_off_sweeps(self, conn: StoreConnection) -> None:
        """Keep sweep batches out until *conn*'s transaction ends: a writer that can
        create a hold (a version, a name, an alias or a pending change, a pointer, a
        publication, a root, a required edge) calls it before any other lock.

        A batch takes the sweep's key exclusively and reads the holds again under it, so
        no hold lands while it claims, which on Postgres a claim could otherwise act on
        unseen (SQLite's write lock already serializes them). A cleanup_failed batch
        takes it exclusively too. Before any other lock, or a writer holding a row waits
        on a batch that waits on the row.
        """
        self._dialect.share_write(conn, _SWEEP_KEY)

    @staticmethod
    def _results_of(conn: StoreConnection, ids: Collection[str]) -> dict[str, list[int]]:
        """Each of *ids*' ready and superseded versions, newest (its current value) first."""
        results: dict[str, list[int]] = {}
        ordered = sorted(ids)
        for start in range(0, len(ordered), 500):
            batch = ordered[start : start + 500]
            marks = ", ".join("?" for _ in batch)
            for row in conn.execute(
                f"SELECT id, version FROM artifact_versions WHERE id IN ({marks}) "
                "AND minted = 0 AND state IN ('ready', 'superseded')",
                batch,
            ).fetchall():
                results.setdefault(row["id"], []).append(row["version"])
        for numbers in results.values():
            numbers.sort(reverse=True)
        return results

    def _take(
        self,
        conn: StoreConnection,
        group: Sequence[StoreRow],
        protected: set[tuple[str, int]],
        stayed: set[tuple[str, int]],
        namers: Mapping[tuple[str, int], set[tuple[str, int]]],
    ) -> list[StoreRow] | None:
        """Delete *group*'s rows, one or several that need each other gone first, all or
        none; the rows as claimed, or None when any one stays.

        Re-checked here, not trusted from the selection: each row is claimed only if
        nothing used or held it since, and none may be needed from outside the group: a
        pointer at it, a requirer of its tenant, a lower version of an id whose top it
        takes. The claim's no-op UPDATE locks the row, so a use cannot land between it
        and the DELETE.
        """
        keys = {(row["id"], row["version"]) for row in group}
        label = ", ".join(f"{a}@v={v}" for a, v in sorted(keys))
        if any(namers.get(key, set()) & stayed for key in keys):
            logger.info("garbage_collect: keeping %s, a folder naming one stayed.", label)
            return None
        if keys & protected:
            logger.info("garbage_collect: keeping %s, one held since they were selected.", label)
            return None
        # A savepoint: on Postgres a failed statement aborts the whole transaction, and
        # the batch's commit would then silently roll back every row.
        conn.execute("SAVEPOINT gc_group")
        try:
            # Statements over the whole group, not one per row: a batch holds every
            # writer that can create a hold off, and a long group (an id's versions each
            # reading the one before) cost several round trips a row on Postgres.
            claimed = self._claim_unheld(conn, group)
            taken = claimed is not None and not self._needed_outside(conn, keys)
            if taken:
                self._delete_versions_children(conn, keys)
                for chunk in _chunks(sorted(keys)):
                    rows, params = _key_rows(chunk)
                    conn.execute(
                        f"DELETE FROM artifact_versions WHERE (id, version) IN ({rows})", params
                    )
        except self._dialect.integrity_error:
            # A name or alias pointed at one since the claim: the pointer wins.
            taken = False
        if not taken:
            conn.execute("ROLLBACK TO SAVEPOINT gc_group")
            logger.info(
                "garbage_collect: keeping %s, one used or held since they were selected.", label
            )
        conn.execute("RELEASE SAVEPOINT gc_group")
        return claimed if taken else None

    def _claim_unheld(
        self, conn: StoreConnection, group: Sequence[StoreRow]
    ) -> list[StoreRow] | None:
        """Lock *group*'s versions; the rows as locked, if every one is still there, used
        no later than when it was selected, and unheld, else None.

        Which keys their bytes are under is read here too: a delete since the selection
        may have given a pointer a copy of its own.

        The use and the holds are read after the lock, not in its statement: on Postgres
        a statement judges its own subqueries from a snapshot older than its wait for the
        rows, and what committed during that wait shows only in a later read.
        """
        selected = {(row["id"], row["version"]): row["used"] for row in group}
        keys = sorted(selected)
        for chunk in _chunks(keys):
            rows, params = _key_rows(chunk)
            locked = conn.execute(
                f"UPDATE artifact_versions SET state = state WHERE (id, version) IN ({rows})",
                params,
            ).rowcount
            if locked != len(chunk):
                return None
        claimed: list[StoreRow] = []
        for chunk in _chunks(keys):
            rows, params = _key_rows(chunk)
            for row in conn.execute(
                "SELECT id, version, COALESCE(last_used_at, created_at) AS used, "
                "blob_attempt, blob_of, superseded_by, byte_size "
                f"FROM artifact_versions WHERE (id, version) IN ({rows})",
                params,
            ).fetchall():
                if row["used"] > selected[(row["id"], row["version"])]:
                    return None
                claimed.append(row)
        return None if self._held_among(conn, keys) else claimed

    @staticmethod
    def _held_among(conn: StoreConnection, keys: Sequence[tuple[str, int]]) -> bool:
        """Whether anything in ``_HOLD_SOURCES`` names one of *keys*.

        An approval consumes its pending change and writes the alias in one commit, so
        this sees one or the other; a request comes after the claim only by waiting on
        its row lock, and then finds the version gone.
        """
        for chunk in _chunks(keys):
            rows, params = _key_rows(chunk)
            held = conn.execute(
                " UNION ALL ".join(
                    f"SELECT 1 FROM {table} WHERE "
                    + (f"{where} AND " if where else "")
                    + f"(artifact_id, version) IN ({rows})"
                    for table, where in _HOLD_SOURCES
                ),
                params * len(_HOLD_SOURCES),
            ).fetchone()
            if held is not None:
                return True
        return False

    @staticmethod
    def _needed_outside(conn: StoreConnection, keys: set[tuple[str, int]]) -> bool:
        """Whether a version not in *keys* needs one of them: points at it, requires it
        within its tenant, or is a version of an id whose top *keys* hold."""
        refs = sorted(f"{artifact_id}@v={version}" for artifact_id, version in keys)
        for chunk in _chunks(refs):
            marks = ", ".join("?" for _ in chunk)
            for row in conn.execute(
                f"SELECT id, version FROM artifact_versions WHERE superseded_by IN ({marks})",
                list(chunk),
            ).fetchall():
                if (row["id"], row["version"]) not in keys:
                    return True
        for chunk in _chunks(sorted(keys)):
            rows, params = _key_rows(chunk)
            for row in conn.execute(
                "SELECT e.from_artifact_id AS id, e.from_version AS version "
                "FROM retention_edges e JOIN artifact_versions av "
                "ON av.id = e.to_artifact_id AND av.version = e.to_version "
                f"WHERE (av.id, av.version) IN ({rows}) AND e.tenant = COALESCE(av.tenant, '')",
                params,
            ).fetchall():
                if (row["id"], row["version"]) not in keys:
                    return True
        numbers: dict[str, set[int]] = {}
        for chunk in _chunks(sorted({artifact_id for artifact_id, _ in keys})):
            marks = ", ".join("?" for _ in chunk)
            for row in conn.execute(
                f"SELECT id, version FROM artifact_versions WHERE id IN ({marks})", list(chunk)
            ).fetchall():
                numbers.setdefault(row["id"], set()).add(row["version"])
        for artifact_id, present in numbers.items():
            mine = {version for a, version in keys if a == artifact_id}
            if max(present) in mine and present - mine:
                return True
        return False

    def _with_their_pointers(
        self,
        conn: StoreConnection,
        chosen: dict[tuple[str, int], StoreRow],
        candidates: list[StoreRow],
        pointers: dict[tuple[str, int], tuple[str, int]],
    ) -> dict[tuple[str, int], StoreRow]:
        """``chosen`` without version gaps, with each chosen canonical's pointers.

        A version overtaken by a duplicate reads its canonical's bytes, so it goes with
        the canonical; a canonical whose pointer must stay (held, recently used, or the
        top of its id) stays too. *pointers* is ``_Holds.canonical``: one made since is
        a reader the claim of its canonical finds.
        """
        by_key = {(row["id"], row["version"]): row for row in candidates}
        # A pointer the gap rule dropped is never offered again, so this ends.
        dropped: set[tuple[str, int]] = set()
        while True:
            gapless = self._without_version_gaps(conn, chosen)
            dropped |= chosen.keys() - gapless.keys()
            chosen = gapless
            changed = False
            for pointer, canonical in pointers.items():
                if canonical not in chosen or pointer in chosen:
                    continue
                if pointer in by_key and pointer not in dropped:
                    chosen[pointer] = by_key[pointer]
                else:
                    del chosen[canonical]
                changed = True
            if not changed:
                return chosen

    @staticmethod
    def _folder_unit(
        key: tuple[str, int],
        used: float,
        folders: dict[tuple[str, int], set[tuple[str, int]]],
        namers: dict[tuple[str, int], set[tuple[str, int]]],
        candidates: dict[tuple[str, int], StoreRow],
        chosen: dict[tuple[str, int], StoreRow],
    ) -> set[tuple[str, int]] | None:
        """*key* with its folder, for the byte cap to evict as one; ``None`` if it must stay.

        A file takes every manifest naming it and a manifest the files only it names, each
        a candidate used no later than *used*: a folder's last use is its newest member's.
        A file stays while a manifest naming it cannot go.
        """
        unit = {key}
        pending = [key]
        while pending:
            node = pending.pop()
            for manifest in namers.get(node, ()):
                if manifest in unit or manifest in chosen:
                    continue
                if manifest not in candidates or candidates[manifest]["used"] > used:
                    return None
                unit.add(manifest)
                pending.append(manifest)
            for named in folders.get(node, ()):
                if named in unit or named in chosen or named not in candidates:
                    continue
                if not all(m in unit or m in chosen for m in namers[named]):
                    continue
                if candidates[named]["used"] > used:
                    return None
                unit.add(named)
                pending.append(named)
        return unit

    @staticmethod
    def _without_version_gaps(
        conn: StoreConnection, chosen: dict[tuple[str, int], StoreRow]
    ) -> dict[tuple[str, int], StoreRow]:
        """``chosen``, less any id's highest version whose lower versions stay.

        No longer what keeps a number from being handed out again (``artifact_high_water``
        does, for every delete); a sweep still takes an id from the top down.
        """
        by_id: dict[str, int] = {}
        for artifact_id, _ in chosen:
            by_id[artifact_id] = by_id.get(artifact_id, 0) + 1
        ids = list(by_id)
        tops: dict[str, tuple[int, int]] = {}
        for start in range(0, len(ids), 500):
            batch = ids[start : start + 500]
            placeholders = ", ".join("?" for _ in batch)
            for row in conn.execute(
                "SELECT id, MAX(version) AS top, COUNT(*) AS n FROM artifact_versions "
                f"WHERE id IN ({placeholders}) GROUP BY id",
                batch,
            ).fetchall():
                tops[row["id"]] = (row["top"], row["n"])
        # An id with no row left (another sweep took it meanwhile) is dropped.
        return {
            key: row
            for key, row in chosen.items()
            if key[0] in tops
            and not (key[1] == tops[key[0]][0] and by_id[key[0]] < tops[key[0]][1])
        }

    def get_usage(
        self, tenant: str | None = None, *, include_tenantless: bool = True
    ) -> StoreUsage:
        """Get artifact store usage statistics, optionally for one tenant: :meth:`stats`,
        with the ids, the versions no name points at, and the span.

        ``include_tenantless`` counts legacy tenantless rows as the tenant's: right
        for visibility, wrong for metering.
        """
        conn = self._get_connection()
        try:
            stats, row = self._stats_on(conn, tenant, include_tenantless, with_span=True)
            scope = (
                f" AND {_in_tenant('av.tenant', include_tenantless)}" if tenant is not None else ""
            )
            unreferenced = one(
                conn.execute(
                    f"""
                    SELECT COUNT(*) as count
                    FROM artifact_versions av
                    LEFT JOIN artifact_names an
                        ON av.id = an.artifact_id AND av.version = an.version
                    WHERE an.name IS NULL AND av.state = 'ready'{scope}
                    """,
                    [tenant] if tenant is not None else [],
                )
            )
        finally:
            conn.close()
        return {
            **stats,
            "unique_artifacts": row["unique_artifacts"],
            "unreferenced_count": unreferenced["count"],
            "oldest_artifact": row["oldest_artifact"],
            "newest_artifact": row["newest_artifact"],
        }

    # --- Maintenance (legacy) ---

    def sweep_zombie_builds(self, max_age_seconds: float = 3600) -> int:
        """Mark ``building`` artifacts older than ``max_age_seconds`` as failed; return the count.

        A row a build with a live lease may still write is spared: the build's target,
        its releases' outputs, and every row of its computation (``computation_key``).
        Live by the database's clock, as ``BuildStore.now`` reads it by default; the age
        is by this host's.
        Any other old enough ``building`` row is demoted, which is safe only where no
        writer without a lease holds one that long: a server before its build runner
        accepts work, or a notebook's own store.
        """
        conn = self._get_connection()
        try:
            now = time.time()
            spared = ""
            params: list[float] = [now - max_age_seconds]
            # A long run's placeholder and staged files are older than any cutoff.
            if self._dialect.column_exists(conn, "artifact_builds", "computation_key"):
                spared = """
                  AND NOT EXISTS (
                      SELECT 1 FROM artifact_builds b
                      WHERE b.state = 'building' AND b.lease_expires_at >= ?
                        AND ((b.artifact_id = artifact_versions.id
                              AND b.version = artifact_versions.version)
                             OR b.computation_key = artifact_versions.computation_key
                             OR b.build_id IN (SELECT r.build_id FROM build_releases r
                                               WHERE r.release_id = artifact_versions.release_id)))
                """
                # By the database's clock, as every lease decision is: a sweeping host
                # whose clock runs ahead would otherwise demote a live build's rows.
                params.append(self._dialect.server_time(conn))
            cursor = conn.execute(
                f"""
                UPDATE artifact_versions
                SET state = 'failed'
                WHERE state = 'building' AND created_at < ?{spared}
                """,
                params,
            )
            conn.commit()
            return cursor.rowcount
        finally:
            conn.close()

    def install_guards(self) -> list[str]:
        """Install Postgres triggers that refuse what no store call does; idempotent.

        Once installed, even direct SQL cannot change what a ``ready`` or ``superseded``
        version recorded (a digest, lineage or definition may be filled where empty) or
        the bytes it reads, nor move it back to ``building`` or ``failed``; cannot delete
        a version a retention root (a pin among them) holds; and cannot ``TRUNCATE`` a
        ledger table. Every store
        call keeps working: none does any of these. A role that owns the tables can
        still drop the triggers, so the guard binds a role that does not.

        Making a trigger locks its table, so the first install, and one after an upgrade
        whose migration rebuilt a table, runs while no writer does; an install that finds
        every trigger in place only replaces the functions. Only tables that exist are
        guarded against ``TRUNCATE``: call it once the stores you use (builds, releases,
        the graph) have opened. Returns the tables so guarded.

        Raises:
            ValueError: The store is not on Postgres.
        """
        if self._dialect.name != "postgres":
            raise ValueError("guards are Postgres triggers; this store is on SQLite")
        every = [name for name, _ in LEDGER_TABLES] + list(TRANSIENT_TABLES)
        conn = self._get_connection()
        try:
            # One installer at a time: two would race on the same triggers.
            self._dialect.begin_write(conn, "vestigo/guards")
            schema = one(conn.execute("SELECT current_schema() AS name"))["name"]
            conn.executescript(_GUARD_FUNCTIONS_SQL.format(schema=_quote_identifier(schema)))
            guarded = [table for table in every if self._dialect.schema_exists(conn, table)]
            for trigger, only, event, level in _GUARD_TRIGGERS:
                for table in [only] if only is not None else guarded:
                    if not conn.execute(
                        "SELECT 1 FROM pg_catalog.pg_trigger "
                        "WHERE tgrelid = to_regclass(?) AND tgname = ?",
                        (f"{_quote_identifier(schema)}.{table}", trigger),
                    ).fetchone():
                        conn.executescript(
                            f"CREATE TRIGGER {trigger} BEFORE {event} ON {table} "
                            f"FOR EACH {level} EXECUTE FUNCTION {trigger}()"
                        )
            conn.commit()
        finally:
            conn.close()
        return guarded

    def verify_artifacts(self, tenant: str | None = None) -> list[VerifyFinding]:
        """Check every ready or superseded artifact's blob against its metadata.

        The blob must exist and match its recorded digest. A blob whose declared content
        type has a registered validator (:func:`register_validator`) must also parse, and
        match ``row_count`` when one was recorded. Returns one ``{"artifact_id",
        "version", "state", "problem", "detail"}`` dict per problem; empty means
        consistent. A blob is streamed through the digest, except one a validator
        checks, which is read whole once; a version whose spec cannot be read is
        checked as declaring no content type.
        """
        conn = self._get_connection()
        try:
            query = """
                SELECT id, version, state, row_count, content_sha256, blob_attempt, superseded_by,
                       blob_of, transform_spec
                FROM artifact_versions
                WHERE state IN ('ready', 'superseded')
            """
            params: list[str] = []
            if tenant is not None:
                query += f" AND {_in_tenant('tenant', True)}"
                params.append(tenant)
            rows = conn.execute(query, params).fetchall()
            stored = {(row["id"], row["version"]): row for row in rows}
        finally:
            conn.close()

        findings: list[VerifyFinding] = []
        for row in rows:
            artifact_id, version = row["id"], row["version"]
            # A version a duplicate build overtook reads its canonical's bytes, and one
            # whose bytes another stored reads them under that one's key.
            blob_owner = _split_ref(row["superseded_by"]) if row["superseded_by"] else None
            owner_id, owner_version = blob_owner or (artifact_id, version)
            owner = stored.get((owner_id, owner_version))
            read = owner["blob_of"] if owner is not None else None
            if read:
                blob_id, owner_version = _split_ref(read)
            else:
                attempt = owner["blob_attempt"] if owner is not None else None
                blob_id = _own_blob_key(owner_id, owner_version, attempt)[0]
            content_type = _declared_content_type(row["transform_spec"])
            validate = _VALIDATORS.get(content_type)
            recorded = row["content_sha256"]
            data: bytes | None = None
            actual: str | None = None
            if validate is not None:
                # The validator contract takes bytes, so these are read whole; every other
                # blob is streamed.
                data = self.blob_store.read_blob(blob_id, owner_version)
                present = data is not None
                if data is not None and recorded:
                    actual = hashlib.sha256(data).hexdigest()
            elif recorded:
                actual = self._streamed_digest(blob_id, owner_version)
                present = actual is not None
            else:
                present = self.blob_store.blob_exists(blob_id, owner_version)
            if not present:
                findings.append(
                    {
                        "artifact_id": artifact_id,
                        "version": version,
                        "state": row["state"],
                        "problem": "missing_blob",
                        "detail": (
                            f"metadata row reads {row['superseded_by']}, whose blob is gone"
                            if blob_owner
                            else f"metadata row reads {read}, whose blob is gone"
                            if read
                            else "metadata row exists but blob is gone"
                        ),
                    }
                )
                continue

            if validate is not None and data is not None:
                try:
                    readable_rows = validate(data)
                except ValueError as e:
                    findings.append(
                        {
                            "artifact_id": artifact_id,
                            "version": version,
                            "state": row["state"],
                            "problem": "invalid_stream",
                            "detail": str(e),
                        }
                    )
                    continue

                if row["row_count"] is not None and readable_rows != row["row_count"]:
                    findings.append(
                        {
                            "artifact_id": artifact_id,
                            "version": version,
                            "state": row["state"],
                            "problem": "row_count_mismatch",
                            "detail": (
                                f"metadata says {row['row_count']}, blob yields {readable_rows}"
                            ),
                        }
                    )

            # The checks above catch bytes that stopped being valid Arrow or stopped holding their
            # claimed rows. A digest catches an in-place value change that keeps both true. Rows
            # with no digest predate the column and are skipped.
            if recorded and actual is not None and actual != recorded:
                findings.append(
                    {
                        "artifact_id": artifact_id,
                        "version": version,
                        "state": row["state"],
                        "problem": "digest_mismatch",
                        "detail": f"recorded {recorded[:12]}…, blob hashes to {actual[:12]}…",
                    }
                )
        return findings

    def cleanup_failed(self, max_age_seconds: float = 3600) -> int:
        """Delete failed artifacts older than ``max_age_seconds``; return the count.

        As the sweep, it leaves an id's highest version while a lower one stays, and it
        spares a version a retention root holds, a publication names or a required edge
        points at: each is a promise someone else was given. A number it frees is never
        handed out again. Each batch commits on its own, so one that raises leaves the
        earlier batches' deletes done.
        """
        cutoff = time.time() - max_age_seconds
        conn = self._get_connection()
        try:
            # The holds here only spare locking a row that stays; the batch looks again.
            cursor = conn.execute(
                f"""
                SELECT id, version FROM artifact_versions av
                WHERE state = 'failed' AND created_at < ?
                  AND NOT EXISTS (SELECT 1 FROM retention_roots r
                                  WHERE r.artifact_id = av.id AND r.version = av.version)
                  AND NOT EXISTS (SELECT 1 FROM artifact_publications p
                                  WHERE p.artifact_id = av.id AND p.version = av.version)
                  AND NOT EXISTS ({_REQUIREMENT_SQL})
                """,
                (cutoff,),
            )
            # Sorted here, not by the database's collation: every writer locking several
            # version rows takes them in this one order.
            candidates = sorted((row["id"], row["version"]) for row in cursor.fetchall())
        finally:
            conn.close()
        removed = start = 0
        # In batches, as the sweep's, capped in rows and in time: each holds the sweep's
        # key exclusively, so every hold writer waits for a batch, not for all.
        while start < len(candidates):
            if start and self._dialect.name == "sqlite":
                # As the sweep pauses: a waiting writer polls the lock rather than queueing.
                time.sleep(_GC_BATCH_PAUSE_SECONDS)
            batch = candidates[start : start + _GC_DELETE_BATCH]
            went, looked_at = self._cleanup_failed_batch(batch, cutoff)
            removed += went
            start += looked_at
        return removed

    def _cleanup_failed_batch(self, batch: list[tuple[str, int]], cutoff: float) -> tuple[int, int]:
        """Delete the failed versions of *batch* that may still go; return how many went
        and how many of *batch* it looked at, at least one, before its time ran out.

        Each row is locked, in key order, and looked at again: since the read an import
        may have filled it, making it a ready version with bytes under another key, a
        root, a publication or a requirement may hold it, or a delete and a new failure
        may have put a younger row at its key. The gap rule then runs on what is left.
        """
        conn = self._get_connection()
        looked_at = 0
        try:
            # The sweep's key exclusively, as a sweep batch takes it: a required edge's
            # writer locks no row of its target, only this key shared, so its edge is
            # committed before the look below or waits for the batch.
            self._dialect.begin_write(conn, _SWEEP_KEY)
            began = time.monotonic()
            locked: dict[tuple[str, int], StoreRow] = {}
            for key in batch:
                if looked_at and time.monotonic() - began >= _GC_BATCH_SECONDS:
                    break
                looked_at += 1
                if not conn.execute(
                    "UPDATE artifact_versions SET last_used_at = last_used_at "
                    "WHERE id = ? AND version = ? AND state = 'failed' AND created_at < ?",
                    (*key, cutoff),
                ).rowcount:
                    continue
                # Under the row lock, which a retain or a publish takes before writing.
                row = conn.execute(
                    f"""
                    SELECT id, version, blob_attempt FROM artifact_versions av
                    WHERE id = ? AND version = ?
                      AND NOT EXISTS (SELECT 1 FROM retention_roots r
                                      WHERE r.artifact_id = av.id AND r.version = av.version)
                      AND NOT EXISTS (SELECT 1 FROM artifact_publications p
                                      WHERE p.artifact_id = av.id AND p.version = av.version)
                      AND NOT EXISTS ({_REQUIREMENT_SQL})
                    """,
                    key,
                ).fetchone()
                if row is not None:
                    locked[key] = row
            rows = list(self._without_version_gaps(conn, locked).values())

            # Metadata first, then blobs: a mid-sweep failure then orphans bytes rather than leaving
            # rows pointing at deleted blobs, as garbage_collect does. A failed build's row
            # still references its version.
            self._delete_versions_children(conn, [(row["id"], row["version"]) for row in rows])
            for row in rows:
                conn.execute(
                    "DELETE FROM artifact_versions WHERE id = ? AND version = ?",
                    (row["id"], row["version"]),
                )
            self._raise_high_water(conn, [(row["id"], row["version"]) for row in rows])
            conn.commit()
        finally:
            conn.close()

        # A failed row's key may be one another version reads: a failed row imported at
        # the number of a deleted version whose bytes are still read.
        self._drop_unread(
            [_own_blob_key(row["id"], row["version"], row["blob_attempt"]) for row in rows]
        )
        return len(rows), looked_at

    def stats(
        self,
        tenant: str | None = None,
        *,
        include_tenantless: bool = True,
        exclude_id_prefix: str | None = None,
    ) -> StoreStats:
        """Get artifact store statistics; ``include_tenantless`` as for :meth:`get_usage`.

        ``exclude_id_prefix`` leaves versions out of the version totals as
        :meth:`list_artifacts` does; ``total_bytes`` still counts an excluded
        version's bytes when an included one reads them (``superseded_by`` or
        ``blob_of``), once.
        ``name_count`` still counts every name.
        """
        conn = self._get_connection()
        try:
            return self._stats_on(conn, tenant, include_tenantless, exclude_id_prefix)[0]
        finally:
            conn.close()

    @staticmethod
    def _stats_on(
        conn: StoreConnection,
        tenant: str | None,
        include_tenantless: bool,
        exclude_id_prefix: str | None = None,
        with_span: bool = False,
    ) -> tuple[StoreStats, StoreRow]:
        """:meth:`stats` on the caller's connection, and the row of its version totals,
        which with *with_span* also holds ``unique_artifacts``, ``oldest_artifact`` and
        ``newest_artifact``."""
        span = (
            ", COUNT(DISTINCT id) AS unique_artifacts, "
            "MIN(created_at) AS oldest_artifact, MAX(created_at) AS newest_artifact"
            if with_span
            else ""
        )
        stats_query = f"""
            SELECT
                COUNT(*) as total_versions,
                COUNT(CASE WHEN state = 'ready' THEN 1 END) as ready_versions,
                COUNT(CASE WHEN state = 'building' THEN 1 END) as building_versions,
                COUNT(CASE WHEN state = 'superseded' THEN 1 END) as superseded_versions,
                COUNT(CASE WHEN state = 'failed' THEN 1 END) as failed_versions,
                COALESCE(SUM(CASE WHEN state = 'ready' THEN row_count END), 0) as total_rows
                {span}
            FROM artifact_versions
        """
        stats_params: list[str] = []
        conditions: list[str] = []
        if tenant is not None:
            conditions.append(_in_tenant("tenant", include_tenantless))
            stats_params.append(tenant)
        if exclude_id_prefix:
            conditions.append(f"NOT {_starts_with('id')}")
            stats_params.extend([exclude_id_prefix, exclude_id_prefix])
        if conditions:
            stats_query += " WHERE " + " AND ".join(conditions)
        row = one(conn.execute(stats_query, stats_params))

        # total_bytes is what versions still store, as a sweep measures the store: older
        # superseded versions count, each blob key once however many versions read it
        # (blob_of), and a pointer reading its canonical's bytes (superseded_by) never.
        scoped = tenant is not None
        in_v = f" AND {_in_tenant('v.tenant', include_tenantless)}" if scoped else ""
        reads = f"""
            SELECT {_blob_key_sql("v")} AS blob_key, v.byte_size
            FROM artifact_versions v
            WHERE v.state IN ('ready', 'superseded') AND v.superseded_by IS NULL{in_v}
        """
        bytes_params: list[str] = [tenant] if scoped else []
        if exclude_id_prefix:
            reads += f" AND NOT {_starts_with('v.id')}"
            bytes_params += [exclude_id_prefix] * 2
            # An included pointer reads its canonical's bytes, which may be excluded.
            in_c = f" AND {_in_tenant('c.tenant', include_tenantless)}" if scoped else ""
            in_p = f"AND {_in_tenant('p.tenant', include_tenantless)}" if scoped else ""
            reads += f"""
                UNION ALL
                SELECT {_blob_key_sql("c")} AS blob_key, c.byte_size
                FROM artifact_versions c
                WHERE c.state IN ('ready', 'superseded') AND c.superseded_by IS NULL
                  AND {_starts_with("c.id")}{in_c}
                  AND EXISTS (SELECT 1 FROM artifact_versions p
                              WHERE p.superseded_by = c.id || '@v=' || c.version
                                AND p.state IN ('ready', 'superseded')
                                AND NOT {_starts_with("p.id")}
                                {in_p})
            """
            bytes_params += (
                [exclude_id_prefix] * 2
                + ([tenant] if scoped else [])
                + [exclude_id_prefix] * 2
                + ([tenant] if scoped else [])
            )
        total_bytes = one(
            conn.execute(
                f"""
                SELECT COALESCE(SUM(byte_size), 0) AS total_bytes FROM (
                    SELECT blob_key, MAX(byte_size) AS byte_size FROM ({reads}) stored
                    GROUP BY blob_key
                ) keyed
                """,
                bytes_params,
            )
        )["total_bytes"]

        if tenant is not None:
            cursor = conn.execute(
                "SELECT COUNT(*) as count FROM artifact_names WHERE "
                + _in_tenant("tenant", include_tenantless),
                (tenant,),
            )
        else:
            cursor = conn.execute("SELECT COUNT(*) as count FROM artifact_names")
        names_count = one(cursor)["count"]

        stats: StoreStats = {
            "total_versions": row["total_versions"],
            "ready_versions": row["ready_versions"],
            "building_versions": row["building_versions"],
            "superseded_versions": row["superseded_versions"],
            "failed_versions": row["failed_versions"],
            # int(): SUM over a BIGINT column is numeric in Postgres and
            # arrives as Decimal, which breaks arithmetic like
            # total_bytes / 1024**3 for in-process callers.
            "total_bytes": int(total_bytes),
            "total_rows": int(row["total_rows"]),
            "name_count": names_count,
        }
        return stats, row


# --- Module-level singleton (initialized lazily) ---

_artifact_store: ArtifactStore | None = None


def get_artifact_store(
    artifact_dir: Path | None = None,
    blob_store: BlobStore | None = None,
    dialect: SqlDialect | None = None,
) -> ArtifactStore | None:
    """Get the artifact store singleton, or None if it was never created.

    The first call with an ``artifact_dir`` creates it from the arguments; later calls
    may name the same directory again, and their other arguments are ignored.

    Raises:
        ValueError: If ``artifact_dir`` names another directory than the store held:
            its writes would land in the first store.
    """
    global _artifact_store
    if _artifact_store is None:
        if artifact_dir is not None:
            _artifact_store = ArtifactStore(artifact_dir, blob_store=blob_store, dialect=dialect)
    elif artifact_dir is not None and (
        Path(artifact_dir).resolve() != _artifact_store.artifact_dir.resolve()
    ):
        raise ValueError(
            f"the artifact store singleton is open at {_artifact_store.artifact_dir}, "
            f"not {artifact_dir}"
        )
    return _artifact_store


def reset_artifact_store() -> None:
    """Close and drop the artifact store singleton (for testing)."""
    global _artifact_store
    if _artifact_store is not None:
        _artifact_store.close()
    _artifact_store = None
