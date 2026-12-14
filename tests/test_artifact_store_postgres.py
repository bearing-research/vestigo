"""The artifact store running on Postgres instead of SQLite.

Exercises the same ``ArtifactStore`` methods personal mode uses against a real server, so the port
is proven by behaviour rather than rendered SQL. Requires Docker and the ``postgres`` extra.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import secrets
import threading
import time
from dataclasses import replace

import anyio.to_thread
import psycopg
import pytest
from race_helpers import first_paused, until_it_waits

import vestigo.build_store
from vestigo.build_store import BuildStore
from vestigo.graph import Edge, NodeSpec, Traversal
from vestigo.operations import AuditEvent, InsertAuditEvent
from vestigo.provenance import TransformSpec
from vestigo.releases import ReleaseStore
from vestigo.sql_backend import SERVER_THREAD_LIMIT, PostgresDialect, advisory_lock_id, one
from vestigo.store import (
    _LATEST_SCHEMA_VERSION,
    _SWEEP_KEY,
    ArtifactIdTaken,
    ArtifactImportConflict,
    ArtifactNotFoundError,
    ArtifactStore,
    ArtifactVersion,
    StagedVersion,
    StoreSchemaMismatch,
    publication_id,
)
from vestigo.tables import LEDGER_TABLES, TRANSIENT_TABLES
from vestigo.uris import artifact_uri

pytestmark = [pytest.mark.integration, pytest.mark.slow]

_EVERY_TABLE = ", ".join([name for name, _ in LEDGER_TABLES] + list(TRANSIENT_TABLES))


def _drop_ledger(conn) -> None:
    """Every ledger table, so a test's first boot starts from an empty database."""
    conn.executescript(f"DROP TABLE IF EXISTS {_EVERY_TABLE} CASCADE;")


@pytest.fixture
def store(postgres_store):
    return postgres_store


def _spec() -> TransformSpec:
    return TransformSpec(executor="duckdb_sql_v1", params={"sql": "SELECT 1"}, inputs=[])


class TestPing:
    """The readiness probe's query runs on Postgres."""

    def test_ping_answers_on_a_live_server(self, store):
        store.ping()


class TestSchemaInitialization:
    def test_schema_is_created_without_the_sqlite_migration_path(self, store):
        # supports_legacy_migration is False for Postgres, so _init_schema
        # takes the fresh-schema branch. Reaching a working store at all
        # proves the multi-statement DDL executed.
        assert store.stats()["total_versions"] == 0

    def test_reopening_an_existing_database_is_idempotent(self, postgres_dsn, tmp_path, store):
        # Re-running the CREATE TABLE IF NOT EXISTS script against a populated
        # database must not disturb it.
        version = store.create_artifact("a1", "prov-1", _spec())
        store.write_blob("a1", version, b"bytes")
        store.finalize_artifact("a1", version, "{}", row_count=0, byte_size=0)

        reopened = ArtifactStore(tmp_path / "artifacts", dialect=PostgresDialect(postgres_dsn))
        try:
            assert reopened.get_latest_version("a1") is not None
        finally:
            reopened.close()


_SCHEMAS = ("ledger_a", "Ledger_B")


@pytest.fixture
def schemas(postgres_dsn):
    """Two empty schemas, the second's name mixed-case, and no ledger in ``public``."""
    with psycopg.connect(postgres_dsn, autocommit=True) as conn:
        conn.execute(f"DROP TABLE IF EXISTS {_EVERY_TABLE} CASCADE")
        for schema in _SCHEMAS:
            conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
            conn.execute(f'CREATE SCHEMA "{schema}"')
    yield _SCHEMAS
    with psycopg.connect(postgres_dsn, autocommit=True) as conn:
        for schema in _SCHEMAS:
            conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


def _direct_sql(dsn: str, sql: str) -> None:
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(sql)


def _tables_in(dsn: str, schema: str) -> set[str]:
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            "SELECT tablename FROM pg_catalog.pg_tables WHERE schemaname = %s", (schema,)
        ).fetchall()
    return {row[0] for row in rows}


class TestASchemaOfItsOwn:
    def test_every_ledger_table_goes_in_the_schema(self, postgres_dsn, schemas, tmp_path):
        dialect = PostgresDialect(postgres_dsn, schema=schemas[0])
        store = ArtifactStore(tmp_path / "artifacts", dialect=dialect)
        builds = BuildStore(store.db_path, dialect=dialect)
        try:
            version = store.create_artifact("a1", "prov-1", _spec())
            store.write_blob("a1", version, b"bytes")
            store.finalize_artifact("a1", version, "{}", row_count=0, byte_size=5)
        finally:
            builds.close()
            store.close()
            dialect.close()

        every = {name for name, _ in LEDGER_TABLES} | set(TRANSIENT_TABLES)
        assert every <= _tables_in(postgres_dsn, schemas[0])
        assert not every & _tables_in(postgres_dsn, "public")

    def test_two_schemas_hold_two_ledgers(self, postgres_dsn, schemas, tmp_path):
        opened = []
        try:
            for schema in schemas:
                dialect = PostgresDialect(postgres_dsn, schema=schema)
                opened.append(dialect)
                store = ArtifactStore(tmp_path / schema, dialect=dialect)
                opened.append(store)
                version = store.create_artifact("same-id", f"prov-{schema}", _spec())
                store.write_blob("same-id", version, schema.encode())
                store.finalize_artifact("same-id", version, "{}", row_count=0, byte_size=8)
            for schema, store in zip(schemas, opened[1::2], strict=True):
                latest = store.get_latest_version("same-id")
                assert latest is not None and latest.version == 1
                assert latest.provenance_hash == f"prov-{schema}"
                assert store.read_blob("same-id", 1) == schema.encode()
        finally:
            for closable in reversed(opened):
                closable.close()

    def test_a_schema_that_does_not_exist_is_refused_by_name(self, postgres_dsn, schemas):
        # Unquoted DDL folds "Ledger_B" to ledger_b, which is not the schema named.
        dialect = PostgresDialect(postgres_dsn, schema="ledger_b")
        try:
            with pytest.raises(ValueError, match="'ledger_b' does not exist"):
                dialect.connect()
        finally:
            dialect.close()

    def test_a_schema_the_role_cannot_use_is_named_as_such(self, postgres_dsn, schemas):
        role = f"no_usage_{secrets.token_hex(4)}"
        _direct_sql(postgres_dsn, f"CREATE ROLE {role} LOGIN PASSWORD 'pw'")
        dialect = PostgresDialect(
            psycopg.conninfo.make_conninfo(postgres_dsn, user=role, password="pw"),
            schema=schemas[0],
        )
        try:
            with pytest.raises(ValueError, match="exists, but this role cannot use it"):
                dialect.connect()
        finally:
            dialect.close()
            _direct_sql(postgres_dsn, f"DROP ROLE {role}")

    def test_a_check_that_could_not_run_publishes_no_pool(self, postgres_dsn, schemas, monkeypatch):
        # A pool published before its check would hand out unchecked connections from
        # then on, here as on a server briefly down at the first connect.
        dialect = PostgresDialect(postgres_dsn, schema=schemas[0])
        checked = dialect._require_schema

        def unreachable(pool):
            raise psycopg.OperationalError("server closed the connection")

        try:
            monkeypatch.setattr(dialect, "_require_schema", unreachable)
            with pytest.raises(psycopg.OperationalError):
                dialect.connect()
            assert dialect._pool is None

            monkeypatch.setattr(dialect, "_require_schema", checked)
            conn = dialect.connect()
            try:
                assert one(conn.execute("SELECT current_schema() AS s"))["s"] == schemas[0]
            finally:
                conn.close()
        finally:
            dialect.close()

    @pytest.mark.parametrize(
        "schema", ["", "1st", "two words", 'quo"te', "a-b", "x" * 64, "pg_catalog", "PG_temp"]
    )
    def test_a_name_options_could_not_carry_is_refused(self, schema):
        with pytest.raises(ValueError, match="schema must be"):
            PostgresDialect("postgresql:///x", schema=schema)


class TestRoundTrip:
    def test_create_finalize_and_find_by_provenance(self, store):
        version = store.create_artifact("a1", "prov-1", _spec())
        store.write_blob("a1", version, b"payload")
        store.finalize_artifact("a1", version, '{"f": []}', row_count=1, byte_size=7)

        found = store.find_by_provenance("prov-1")
        assert found is not None
        assert found.id == "a1"
        assert store.read_blob("a1", version) == b"payload"

    def test_an_import_keeps_its_id_and_reads_its_bytes(self, store):
        version = store.create_artifact("src", "prov-import", _spec())
        store.write_blob("src", version, b"payload")
        store.finalize_artifact("src", version, "{}", row_count=1, byte_size=7)
        record = replace(
            store.get_artifact("src", version), id="copied", provenance_hash="prov-other"
        )

        assert store.import_artifact(record, b"payload").written is True
        assert store.read_blob("copied", version) == b"payload"

    def test_an_id_is_held_by_the_tenant_of_its_first_version(self, store):
        assert store.id_tenant("held") is None
        store.create_artifact("held", "prov-held", _spec(), tenant="team-a")

        assert store.id_tenant("held") == "team-a"

    def test_another_tenant_cannot_create_under_a_held_id(self, store):
        store.create_artifact("held", "prov-held", _spec(), tenant="team-a")

        with pytest.raises(ArtifactIdTaken):
            store.create_artifact("held", "prov-other", _spec(), tenant="team-b")
        with pytest.raises(ArtifactIdTaken):
            store.create_artifact("held", "prov-other", _spec())
        assert store.create_artifact("held", "prov-again", _spec(), tenant="team-a") == 2

    def test_another_tenant_cannot_import_under_a_held_id(self, store):

        version = store.create_artifact("held", "prov-held", _spec(), tenant="team-a")
        store.write_blob("held", version, b"payload")
        store.finalize_artifact("held", version, "{}", row_count=1, byte_size=7)
        record = replace(store.get_artifact("held", version), tenant="team-b")

        with pytest.raises(ArtifactImportConflict):
            store.import_artifact(record, b"payload")
        with pytest.raises(ArtifactImportConflict):
            store.import_artifact(replace(record, version=2), b"payload")
        assert store.get_artifact("held", 2) is None

    def test_versions_increment(self, store):
        assert store.create_artifact("a1", "p1", _spec()) == 1
        assert store.create_artifact("a1", "p2", _spec()) == 2
        assert store.create_artifact("a1", "p3", _spec()) == 3

    def test_name_pointer_resolves(self, store):
        version = store.create_artifact("a1", "prov-1", _spec())
        store.write_blob("a1", version, b"bytes")
        store.finalize_artifact("a1", version, "{}", row_count=0, byte_size=0)
        store.set_name("daily_revenue", "a1", version)

        resolved = store.resolve_name("daily_revenue")
        assert resolved is not None
        assert resolved.id == "a1"

    def test_ancestors_are_read_through_their_input_edges(self, store):
        """The ACL's lineage walk: rows matched on (id, version) pairs, read by column name."""
        scan = TransformSpec(executor="scan@v1", params={}, inputs=["file:///wh#secret.events"])
        store.create_artifact("scan", "p-scan", scan)
        mid_input = "vestigo://artifact/scan@v=1"
        store.create_artifact("mid", "p-mid", _spec(), input_versions={mid_input: "scan@v=1"})
        top_input = "vestigo://name/mid"
        store.create_artifact("top", "p-top", _spec(), input_versions={top_input: "mid@v=1"})

        specs = store.ancestor_transform_specs(store.get_artifact("top", 1), max_depth=10)

        assert sorted(specs) == sorted([scan.canonical_json, _spec().canonical_json])

    def test_name_reads_are_listed_per_tenant(self, store):
        edges = {"vestigo://name/taxi/model@champion": "m@v=1"}
        for artifact_id, tenant in (("ours", "team-a"), ("theirs", "team-b")):
            version = store.create_artifact(
                artifact_id, f"p-{artifact_id}", _spec(), input_versions=edges, tenant=tenant
            )
            store.write_blob(artifact_id, version, b"bytes")
            store.finalize_artifact(artifact_id, version, "{}", row_count=0, byte_size=0)

        assert store.list_name_reads(tenant="team-a") == [("team-a", "ours", "taxi/model@champion")]
        assert [read[:2] for read in store.list_name_reads()] == [
            ("team-a", "ours"),
            ("team-b", "theirs"),
        ]

    def test_tags_and_aliases_round_trip(self, store):
        # Exercises _REGISTRY_SCHEMA_SQL, which carries the one AUTOINCREMENT
        # column in the schema (registry_audit.seq).
        version = store.create_artifact("a1", "prov-1", _spec())
        store.write_blob("a1", version, b"bytes")
        store.finalize_artifact("a1", version, "{}", row_count=0, byte_size=0)
        store.set_name("model", "a1", version)
        store.set_alias("model", "champion", "a1", version)
        store.set_tag("a1", version, "auc", "0.91")

        assert store.get_tags("a1", version)["auc"] == "0.91"
        resolved = store.resolve_alias("model", "champion")
        assert resolved is not None and resolved.id == "a1"

    def test_audit_rows_are_dict_convertible(self, store):
        # read_audit does `dict(row)`, which needs the row factory to behave
        # like a Mapping rather than a tuple.
        version = store.create_artifact("a1", "prov-1", _spec())
        store.write_blob("a1", version, b"bytes")
        store.finalize_artifact("a1", version, "{}", row_count=0, byte_size=0)
        store.set_name("model", "a1", version)

        audit = store.read_audit()
        assert audit
        assert all(isinstance(entry, dict) for entry in audit)
        assert any(entry.get("name") == "model" for entry in audit)

    def test_a_credit_change_is_one_event(self, store):
        version = store.create_artifact("a1", "prov-1", _spec())
        store.write_blob("a1", version, b"payload")
        store.finalize_artifact("a1", version, "{}", row_count=0, byte_size=7)
        publication = store.publish_artifact("a1", version)

        store.update_publication_credits(publication.token, authors=[{"name": "F. Li"}])

        assert [(e["action"], e["value"]) for e in store.read_events()] == [
            ("publish", publication.id),
            ("credit", publication.id),
        ]


class TestColumnWidths:
    """Both numeric column types are narrower in Postgres than in SQLite."""

    def test_byte_size_holds_an_artifact_over_two_gigabytes(self, store):
        # Postgres INTEGER is int4, capped at 2147483647. Overflow raises
        # NumericValueOutOfRange, a DataError the finalize handler does not catch, so the
        # blob is written and the row is stranded in 'building' forever.
        version = store.create_artifact("big", "prov-big", _spec())
        three_gib = 3 * 1024**3
        store.write_blob("big", version, b"bytes")
        store.finalize_artifact("big", version, "{}", row_count=1, byte_size=three_gib)

        artifact = store.get_artifact("big", version)
        assert artifact is not None
        assert artifact.byte_size == three_gib
        assert artifact.state == "ready"

    def test_row_count_holds_more_than_two_billion_rows(self, store):
        version = store.create_artifact("wide", "prov-wide", _spec())
        rows = 5_000_000_000
        store.write_blob("wide", version, b"bytes")
        store.finalize_artifact("wide", version, "{}", row_count=rows, byte_size=1)
        assert store.get_artifact("wide", version).row_count == rows


class TestConcurrentSchemaInitialization:
    """Every node runs _init_schema at startup, against one database."""

    def test_simultaneous_first_boots_all_succeed(self, postgres_dsn, tmp_path):
        # CREATE TABLE IF NOT EXISTS is not concurrency-safe in Postgres: simultaneous
        # creators race in the system catalog and all but one fail with a duplicate key on
        # pg_type_typname_nsp_index. Multi-node boot is the whole point of this backend.
        dialect = PostgresDialect(postgres_dsn)
        conn = dialect.connect()
        try:
            _drop_ledger(conn)
            conn.commit()
        finally:
            conn.close()
            dialect.close()

        errors: list[Exception] = []
        booted: list[ArtifactStore] = []
        barrier = threading.Barrier(8)

        def boot(i: int) -> None:
            try:
                # Bounded: a thread that never starts breaks the barrier into errors.
                barrier.wait(timeout=30)
                booted.append(
                    ArtifactStore(tmp_path / f"node{i}", dialect=PostgresDialect(postgres_dsn))
                )
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=boot, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert errors == []


class TestAggregateReturnTypes:
    """Postgres aggregates do not have SQLite's return types."""

    def test_stats_totals_are_ints_not_decimals(self, store):
        # SUM over a BIGINT column is `numeric` in Postgres and arrives as
        # Decimal, so an in-process caller doing total_bytes / 1024**3 gets
        # TypeError where the SQLite backend gave a float.
        version = store.create_artifact("a1", "prov-1", _spec())
        store.write_blob("a1", version, b"bytes")
        store.finalize_artifact("a1", version, "{}", row_count=7, byte_size=11)

        stats = store.stats()
        assert isinstance(stats["total_bytes"], int)
        assert isinstance(stats["total_rows"], int)
        assert stats["total_bytes"] / 1024**3 > 0

    def test_usage_totals_are_ints_not_decimals(self, store):
        version = store.create_artifact("a1", "prov-1", _spec())
        store.write_blob("a1", version, b"bytes")
        store.finalize_artifact("a1", version, "{}", row_count=7, byte_size=11)

        usage = store.get_usage()
        assert isinstance(usage["total_bytes"], int)
        assert isinstance(usage["total_rows"], int)


class TestConnectionLimits:
    """SQLite's timeouts had to be carried over, not dropped."""

    def test_lock_timeout_matches_the_sqlite_busy_timeout(self, postgres_dsn):
        # pg_advisory_xact_lock waits forever by default, so a node stalling while holding
        # the global schema lock would hang every other node with no error. The bound
        # matches SQLite's 30s connect timeout.
        dialect = PostgresDialect(postgres_dsn)
        try:
            conn = dialect.connect()
            try:
                assert conn.execute("SHOW lock_timeout").fetchone()[0] == "30s"
            finally:
                conn.close()
        finally:
            dialect.close()

    def test_schema_lock_is_skipped_once_the_schema_exists(self, postgres_dsn, store):
        # The schema lock is global. An ArtifactStore is constructed per
        # session in several places, so taking it on every construction would
        # funnel the whole cluster through one mutex.
        dialect = PostgresDialect(postgres_dsn)
        try:
            conn = dialect.connect()
            try:
                assert dialect.schema_exists(conn) is True
            finally:
                conn.close()
        finally:
            dialect.close()


class TestCanonicalPromotion:
    def test_a_runs_outputs_finalize_together_or_not_at_all(self, store):
        first = store.create_artifact("a1", "shared-prov", _spec())
        store.write_blob("a1", first, b"bytes")
        store.finalize_artifact("a1", first, "{}", row_count=0, byte_size=0)
        x = StagedVersion(
            "a2", store.create_artifact("a2", "shared-prov", _spec()), "{}", 0, 0, "d"
        )
        y = StagedVersion("a3", store.create_artifact("a3", "prov-y", _spec()), "{}", 0, 0, "d")
        z = StagedVersion("a4", store.create_artifact("a4", "prov-z", _spec()), "{}", 0, 0, "d")
        for staged in (x, y, z):
            store.write_blob(staged.artifact_id, staged.version, b"")
        store.fail_artifact("a4", z.version)

        with pytest.raises(ValueError, match="building"):
            store.finalize_canonical_together([y, z])
        assert store.get_artifact("a3", y.version).state == "building"

        finalized = store.finalize_canonical_together([x, y])

        assert [(v.id, v.state) for v in finalized] == [("a2", "ready"), ("a3", "ready")]
        assert store.get_artifact("a1", first).state == "superseded"


class TestFinalizeAndName:
    def test_another_connection_never_sees_ready_without_the_name(self, store, monkeypatch):
        version = store.create_artifact("a1", "prov-1", _spec())
        set_name = store._set_name_in_connection
        seen = []

        def read_elsewhere_then_name(*args, **kwargs):
            # A thread of its own: the pool hands this thread back the same connection.
            reader = threading.Thread(
                target=lambda: seen.append(
                    (store.get_artifact("a1", version).state, store.get_name("the-name"))
                )
            )
            reader.start()
            reader.join()
            set_name(*args, **kwargs)

        monkeypatch.setattr(store, "_set_name_in_connection", read_elsewhere_then_name)

        store.write_blob("a1", version, b"bytes")
        artifact = store.finalize_and_set_name(
            "a1", version, "{}", 0, 0, name="the-name", content_sha256="d" * 64
        )

        assert seen == [("building", None)]
        assert (artifact.state, artifact.content_sha256) == ("ready", "d" * 64)
        name = store.get_name("the-name")
        assert (name.artifact_id, name.version) == ("a1", version)

    def test_a_name_that_cannot_be_written_leaves_the_artifact_building(self, store, monkeypatch):
        version = store.create_artifact("a1", "prov-1", _spec())

        def name_write_fails(*args, **kwargs):
            raise psycopg.OperationalError("connection lost")

        monkeypatch.setattr(store, "_set_name_in_connection", name_write_fails)

        store.write_blob("a1", version, b"bytes")
        with pytest.raises(psycopg.OperationalError):
            store.finalize_and_set_name(
                "a1", version, "{}", 0, 0, name="the-name", content_sha256="d" * 64
            )

        assert store.get_artifact("a1", version).state == "building"
        assert store.find_by_provenance("prov-1") is None


class TestFindReadyAndSetName:
    def _ready(self, store) -> int:
        version = store.create_artifact("a1", "prov-1", _spec())
        store.write_blob("a1", version, b"bytes")
        store.finalize_artifact("a1", version, "{}", 0, 0, content_sha256="d" * 64)
        return version

    def test_it_names_the_ready_version(self, store):
        version = self._ready(store)

        found = store.find_ready_and_set_name("prov-1", "the-name")

        assert (found.id, found.version) == ("a1", version)
        name = store.get_name("the-name")
        assert (name.artifact_id, name.version) == ("a1", version)

    def test_a_rebuild_between_the_lookup_and_the_name_gets_the_name(self, store, monkeypatch):
        first = self._ready(store)
        find = store.find_by_provenance
        rebuilt = []

        def find_then_rebuild(*args, **kwargs):
            found = find(*args, **kwargs)
            if not rebuilt:
                rebuilt.append(store.create_artifact("a1", "prov-1", _spec()))
                store.write_blob("a1", rebuilt[0], b"bytes")
                store.finalize_artifact("a1", rebuilt[0], "{}", 0, 0, content_sha256="e" * 64)
            return found

        monkeypatch.setattr(store, "find_by_provenance", find_then_rebuild)

        found = store.find_ready_and_set_name("prov-1", "the-name")

        assert (found.id, found.version, found.state) == ("a1", rebuilt[0], "ready")
        name = store.get_name("the-name")
        assert (name.artifact_id, name.version) == ("a1", rebuilt[0])
        assert store.get_artifact("a1", first).state == "superseded"


class TestASweepBatchHoldsOffHoldWriters:
    """A sweep batch takes the sweep's key exclusively and every writer that can create a
    hold takes it shared, first, so no hold lands while a batch claims; so does a delete,
    which locks the rows a claim locks, in an order of its own. A cleanup_failed batch
    takes it exclusively, as a sweep batch does, so it too waits for a batch."""

    WRITERS = (
        "create_artifact",
        "import_artifact",
        "import_artifact_lineage",
        "promote_version",
        "stage_promotion",
        "set_name",
        "find_ready_and_set_name",
        "finalize_artifact",
        "finalize_canonical_together",
        "set_alias",
        "request_alias_change",
        "approve_alias_change",
        "publish_artifact",
        "retain",
        "require",
        "accept",
        "apply",
        "delete_artifact",
        "cleanup_failed",
        # Not hold writers: they lock version or tag rows a claim locks (audit G1).
        "set_definitions",
        "set_tag",
        "delete_tag",
        "retire_ready",
    )

    @pytest.mark.parametrize("writer", WRITERS)
    def test_a_hold_writer_waits_for_a_batch_before_it_locks_anything(
        self, store, postgres_dsn, writer
    ):
        version = store.create_artifact("v", "prov-v", _spec())
        store.write_blob("v", version, b"bytes")
        store.finalize_artifact("v", version, "{}", row_count=0, byte_size=5)
        building = store.create_artifact("b", "prov-b", _spec())
        store.write_blob("b", building, b"other")
        record = replace(store.get_artifact("v", version), id="copied", provenance_hash="p2")
        builds = BuildStore(store.db_path, dialect=store.dialect)
        releases = ReleaseStore(store, builds)
        target = store.create_artifact("target", "prov-run", _spec())
        builds.create_build("b1", "target", target, executor_ref="x@v1", computation_key="k")
        assert builds.open_attempt(
            "b1", "a1", writable_until=time.time() + 3600, lease_owner="runner-1"
        )
        release = releases.prepare("b1", "a1", "final")
        if writer == "approve_alias_change":
            store.request_alias_change("m", "prod", "set", "v", version)
        if writer == "cleanup_failed":
            store.fail_artifact("failed", store.create_artifact("failed", "prov-f", _spec()))
        cached = replace(record, id="cached", provenance_hash="p3")
        [node_of_v] = store.graph.put_batch([NodeSpec("test/node", b"payload")])
        if writer == "import_artifact_lineage":
            store.import_artifact(cached, b"bytes")  # as the team cache writes it, no inputs
        lineage = json.dumps({artifact_uri("v", version): f"v@v={version}"})
        event = InsertAuditEvent(AuditEvent("x", "alice"))
        calls = {
            "create_artifact": lambda: store.create_artifact("new", "prov-new", _spec()),
            "import_artifact": lambda: store.import_artifact(record, b"bytes"),
            "import_artifact_lineage": lambda: store.import_artifact(
                replace(cached, input_versions=lineage), b"bytes"
            ),
            "promote_version": lambda: store.promote_version("v", version),
            "stage_promotion": lambda: store.stage_promotion("v", version),
            "set_name": lambda: store.set_name("n", "v", version),
            "find_ready_and_set_name": lambda: store.find_ready_and_set_name("prov-v", "n"),
            "finalize_artifact": lambda: store.finalize_artifact(
                "b", building, "{}", row_count=0, byte_size=5
            ),
            "finalize_canonical_together": lambda: store.finalize_canonical_together(
                [StagedVersion("b", building, "{}", 0, 5, hashlib.sha256(b"other").hexdigest())]
            ),
            "set_alias": lambda: store.set_alias("m", "prod", "v", version),
            "request_alias_change": lambda: store.request_alias_change(
                "m", "prod", "set", "v", version
            ),
            "approve_alias_change": lambda: store.approve_alias_change("m", "prod"),
            "publish_artifact": lambda: store.publish_artifact("v", version),
            "retain": lambda: store.retain("v", version, kind="pin", holder="h"),
            "require": lambda: store.require("b", building, [("v", version)]),
            "accept": lambda: releases.accept(release.release_id, [], [event]),
            "apply": lambda: releases.apply("b1", "a1", [event]),
            "delete_artifact": lambda: store.delete_artifact("v", version),
            "cleanup_failed": lambda: store.cleanup_failed(max_age_seconds=-10),
            "set_definitions": lambda: store.set_definitions({("v", version): node_of_v}),
            "set_tag": lambda: store.set_tag("v", version, "stage", "prod"),
            "delete_tag": lambda: store.delete_tag("v", version, "stage"),
            "retire_ready": lambda: store.retire_ready("v", version),
        }
        errors: list[BaseException] = []

        def write() -> None:
            try:
                calls[writer]()
            except BaseException as exc:
                errors.append(exc)

        node = PostgresDialect(postgres_dsn)  # another node's pool: this thread's is the store's
        batch = node.connect()
        try:
            node.begin_write(batch, _SWEEP_KEY)
            writing = threading.Thread(target=write)
            writing.start()
            until_it_waits(store, writing)
            assert writing.is_alive(), f"{writer} went ahead of the sweep batch"
            # A row lock or a write gives the waiting writer a transaction id, and a key
            # (an id's, a build's, the audit's) is an advisory lock: it locked something
            # before the sweep's key, which can deadlock against a batch.
            held = batch.execute(
                "SELECT count(*) AS n FROM pg_locks held JOIN pg_locks waiting "
                "ON held.pid = waiting.pid WHERE NOT waiting.granted AND held.granted "
                "AND held.locktype IN ('transactionid', 'advisory')"
            ).fetchone()
            assert held["n"] == 0, f"{writer} locked something before the sweep's key"
        finally:
            batch.commit()
            batch.close()
            node.close()
        writing.join()
        assert errors == []

    def test_a_publish_streams_an_unrecorded_digest_before_the_sweeps_key(
        self, store, postgres_dsn, monkeypatch
    ):
        """A row written before digests has its bytes streamed for one, before the key:
        under it, a sweep waiting for the key, and every hold writer queued behind that
        sweep, waited for the whole download."""
        version = store.create_artifact("v", "prov-v", _spec())
        store.write_blob("v", version, b"bytes")
        store.finalize_artifact("v", version, "{}", row_count=0, byte_size=5)
        conn = store._get_connection()
        conn.execute("UPDATE artifact_versions SET content_sha256 = NULL")
        conn.commit()
        conn.close()
        digest = store._streamed_digest
        streamed = []
        monkeypatch.setattr(
            store, "_streamed_digest", lambda *key: streamed.append(key) or digest(*key)
        )
        published, errors = [], []

        def publish() -> None:
            try:
                published.append(store.publish_artifact("v", version))
            except BaseException as exc:
                errors.append(exc)

        node = PostgresDialect(postgres_dsn)
        batch = node.connect()
        try:
            node.begin_write(batch, _SWEEP_KEY)
            publishing = threading.Thread(target=publish)
            publishing.start()
            until_it_waits(store, publishing)
            assert publishing.is_alive()
            assert streamed == [("v", version)], "it streamed under the sweep's key"
        finally:
            batch.commit()
            batch.close()
            node.close()
        publishing.join()

        assert errors == []
        assert published[0].content_sha256 == hashlib.sha256(b"bytes").hexdigest()
        assert streamed == [("v", version)]

    def test_a_name_on_a_version_its_batch_is_taking_waits_and_finds_it_gone(
        self, store, monkeypatch
    ):
        """A name landing on a reader while its batch claimed kept the reader (its row has
        a key) but not its input, which the same batch then took: the name read a version
        whose input was gone."""
        store.create_artifact("i", "prov-i", _spec())
        store.write_blob("i", 1, b"input")
        store.finalize_artifact("i", 1, "{}", row_count=0, byte_size=5)
        store.create_artifact(
            "v", "prov-v", _spec(), input_versions={artifact_uri("i", 1): "i@v=1"}
        )
        store.write_blob("v", 1, b"reader")
        store.finalize_artifact("v", 1, "{}", row_count=0, byte_size=6)

        claiming, release_sweep = threading.Event(), threading.Event()
        errors: list[BaseException] = []
        named: list[BaseException | None] = []
        take = ArtifactStore._take

        def pausing_before_the_reader_s_claim(self, conn, group, *args):
            if any(row["id"] == "v" for row in group):
                claiming.set()
                assert release_sweep.wait(30)
            return take(self, conn, group, *args)

        monkeypatch.setattr(ArtifactStore, "_take", pausing_before_the_reader_s_claim)

        def sweep() -> None:
            try:
                store.garbage_collect(collectable=[("i", 1), ("v", 1)], collect_latest=True)
            except BaseException as exc:
                errors.append(exc)

        def name() -> None:
            try:
                store.set_name("n", "v", 1)
                named.append(None)
            except ArtifactNotFoundError as exc:
                named.append(exc)

        sweeping = threading.Thread(target=sweep)
        sweeping.start()
        assert claiming.wait(30)
        naming = threading.Thread(target=name)
        naming.start()
        until_it_waits(store, naming)
        release_sweep.set()
        sweeping.join()
        naming.join()

        assert errors == []
        if named == [None]:
            assert store.get_artifact("i", 1) is not None, "the name's version lost its input"
        else:
            [refused] = named
            assert isinstance(refused, ArtifactNotFoundError)
            assert store.get_artifact("v", 1) is None


class TestGarbageCollection:
    def test_a_version_an_approval_aliases_after_the_sweep_selected_it_stays(
        self, store, monkeypatch
    ):
        """A sweep selected an unheld version; a change was then requested and approved
        for it. The claim's re-check read no pending change and could not see the
        approval's uncommitted alias, so it deleted the version the approval then
        aliased. Now the batch waits for the approval and reads the alias with the holds."""
        version = store.create_artifact("c1", "prov-c1", _spec())
        store.write_blob("c1", version, b"bytes")
        store.finalize_artifact("c1", version, "{}", row_count=0, byte_size=5)

        selected, release_sweep = threading.Event(), threading.Event()
        aliasing, release_approval = threading.Event(), threading.Event()
        errors: list[BaseException] = []
        begin_write, move = store.dialect.begin_write, ArtifactStore._move_alias

        def pausing_before_the_batch(conn, key):
            if key == _SWEEP_KEY:
                selected.set()
                assert release_sweep.wait(30)
            return begin_write(conn, key)

        def pausing_before_aliasing(self, conn, **kwargs):
            aliasing.set()
            assert release_approval.wait(30)
            return move(self, conn, **kwargs)

        monkeypatch.setattr(store.dialect, "begin_write", pausing_before_the_batch)
        monkeypatch.setattr(ArtifactStore, "_move_alias", pausing_before_aliasing)

        def sweep() -> None:
            try:
                store.garbage_collect(collectable=[("c1", version)], collect_latest=True)
            except BaseException as exc:
                errors.append(exc)

        def approve() -> None:
            try:
                store.approve_alias_change("model", "prod", actor="bob")
            except BaseException as exc:
                errors.append(exc)

        sweeping = threading.Thread(target=sweep)
        sweeping.start()
        assert selected.wait(30)
        assert store.request_alias_change("model", "prod", "set", "c1", version, actor="alice")
        approving = threading.Thread(target=approve)
        approving.start()
        assert aliasing.wait(30)
        release_sweep.set()
        until_it_waits(store, sweeping)
        release_approval.set()
        approving.join()
        sweeping.join()

        assert errors == []
        assert store.get_artifact("c1", version) is not None
        assert store.resolve_alias("model", "prod") is not None

    def test_a_canonical_a_duplicate_points_at_while_the_claim_waits_stays(
        self, store, monkeypatch
    ):
        """A duplicate's finalize locks its canonical and then points at it. A sweep's
        claim of the canonical waited for that lock, then judged the pointer from its
        snapshot from before it, found none, and deleted the canonical under it."""
        canonical = store.create_artifact("c1", "dup", _spec())
        store.write_blob("c1", canonical, b"bytes")
        store.finalize_artifact("c1", canonical, "{}", row_count=0, byte_size=5)
        duplicate = store.create_artifact("p1", "dup", _spec())
        store.write_blob("p1", duplicate, b"bytes")

        holding, release = threading.Event(), threading.Event()
        errors: list[BaseException] = []
        supersede = ArtifactStore._supersede_duplicate

        def pointing_once_the_claim_waits(self, conn, *args):
            holding.set()
            assert release.wait(30)
            return supersede(self, conn, *args)

        monkeypatch.setattr(ArtifactStore, "_supersede_duplicate", pointing_once_the_claim_waits)

        def finalize() -> None:
            try:
                store.finalize_artifact("p1", duplicate, "{}", row_count=0, byte_size=5)
            except BaseException as exc:
                errors.append(exc)

        def sweep() -> None:
            try:
                store.garbage_collect(collectable=[("c1", canonical)], collect_latest=True)
            except BaseException as exc:
                errors.append(exc)

        finalizing = threading.Thread(target=finalize)
        finalizing.start()
        assert holding.wait(30)
        sweeping = threading.Thread(target=sweep)
        sweeping.start()
        until_it_waits(store, sweeping)
        release.set()
        finalizing.join()
        sweeping.join()

        assert errors == []
        with store._get_connection() as conn:
            row = conn.execute(
                "SELECT superseded_by FROM artifact_versions WHERE id = 'p1'"
            ).fetchone()
        assert row["superseded_by"] == f"c1@v={canonical}"
        assert store.get_artifact("c1", canonical) is not None
        assert store.read_blob("p1", duplicate) == b"bytes"

    def test_the_current_value_survives_a_rebuild_in_flight(self, store):
        # The spare-the-current-value clause is a correlated NOT EXISTS; run
        # it on the dialect that has never seen it in a unit test.
        first = store.create_artifact("nb_x_cell_c1_var_df", "prov-v1", _spec())
        store.write_blob("nb_x_cell_c1_var_df", first, b"bytes")
        store.finalize_artifact("nb_x_cell_c1_var_df", first, "{}", row_count=0, byte_size=0)
        store.create_artifact("nb_x_cell_c1_var_df", "prov-v2", _spec())

        assert store.garbage_collect(max_idle_days=0)["deleted_count"] == 0
        assert store.get_latest_version("nb_x_cell_c1_var_df").version == first

    @staticmethod
    def _ready(store, artifact_id: str, provenance: str, *, minted: bool = False) -> int:
        version = store.create_artifact(artifact_id, provenance, _spec(), minted=minted)
        # Distinct bytes, so no two versions share a blob.
        store.write_blob(artifact_id, version, f"{artifact_id}-{version}".encode())
        store.finalize_artifact(artifact_id, version, "{}", row_count=0, byte_size=100)
        return version

    @staticmethod
    def _last_used(store, artifact_id: str, seconds_ago: float) -> None:
        conn = store._get_connection()
        try:
            conn.execute(
                "UPDATE artifact_versions SET created_at = 0, last_used_at = ? WHERE id = ?",
                (time.time() - seconds_ago, artifact_id),
            )
            conn.commit()
        finally:
            conn.close()

    def test_retention_runs_its_queries_on_postgres(self, store):
        """The minted clause, LRU order under a cap, the version-gap GROUP BY and keep-superseded,
        on the only dialect that runs them here.
        """
        oldest = "0b6f2a4e-6d1a-4c0e-9b1e-2f8d6a3c1e01"
        newer = "0b6f2a4e-6d1a-4c0e-9b1e-2f8d6a3c1e02"
        self._ready(store, oldest, "prov-old", minted=True)
        self._ready(store, newer, "prov-new", minted=True)
        for version in range(1, 4):
            self._ready(store, "nb_x_cell_c1_var_df", f"prov-nb-{version}")
        self._last_used(store, oldest, 7200)
        self._last_used(store, newer, 3600)
        self._last_used(store, "nb_x_cell_c1_var_df", 7200)

        # 500 bytes over a 300 cap: down to 240, least recently used first. The
        # notebook output's current value is never a candidate.
        result = store.garbage_collect(max_bytes=300, keep_superseded=1)

        assert result["store_bytes"] == 500
        assert store.get_artifact(oldest, 1) is None
        assert store.get_artifact("nb_x_cell_c1_var_df", 1) is None
        assert store.get_artifact("nb_x_cell_c1_var_df", 3) is not None

        provenance = store.get_artifact("nb_x_cell_c1_var_df", 3).provenance_hash
        store.find_by_provenance(provenance)
        conn = store._get_connection()
        try:
            row = conn.execute(
                "SELECT last_used_at FROM artifact_versions WHERE id = ? AND version = 3",
                ("nb_x_cell_c1_var_df",),
            ).fetchone()
        finally:
            conn.close()
        assert row["last_used_at"] == pytest.approx(time.time(), abs=60)

    def test_a_tenants_sweep_leaves_other_tenants_and_tenantless_rows(self, store):
        ids = {owner: f"0b6f2a4e-6d1a-4c0e-9b1e-2f8d6a3c1e1{n}" for n, owner in enumerate("ab_")}
        for owner, artifact_id in ids.items():
            tenant = None if owner == "_" else owner
            version = store.create_artifact(
                artifact_id, f"p-{owner}", _spec(), tenant=tenant, minted=True
            )
            store.write_blob(artifact_id, version, b"bytes")
            store.finalize_artifact(artifact_id, version, "{}", row_count=0, byte_size=100)
            self._last_used(store, artifact_id, 7200)

        result = store.garbage_collect(max_idle_days=0, tenant="a")

        assert (result["deleted_count"], result["store_bytes"]) == (1, 100)
        assert store.get_artifact(ids["b"], 1) is not None
        assert store.get_artifact(ids["_"], 1) is not None

        result = store.garbage_collect(max_idle_days=0, tenant="a", include_tenantless=True)

        assert (result["deleted_count"], result["store_bytes"]) == (1, 100)
        assert store.get_artifact(ids["_"], 1) is None
        assert store.get_artifact(ids["b"], 1) is not None

    def test_a_hit_during_the_sweep_keeps_the_version(self, store, monkeypatch):
        """Another node's cache hit commits while this sweep is between choosing and deleting."""
        artifact = "0b6f2a4e-6d1a-4c0e-9b1e-2f8d6a3c1e03"
        self._ready(store, artifact, "prov-hit", minted=True)
        self._last_used(store, artifact, 7200)
        chosen_then = ArtifactStore._without_version_gaps

        def hit_after_choosing(conn, chosen):
            # Its own thread, so its own pooled connection and transaction.
            hit = threading.Thread(target=store.find_by_provenance, args=("prov-hit",))
            hit.start()
            hit.join()
            return chosen_then(conn, chosen)

        monkeypatch.setattr(
            ArtifactStore, "_without_version_gaps", staticmethod(hit_after_choosing)
        )

        result = store.garbage_collect(max_idle_days=0, min_idle_seconds=3600)

        assert result["deleted_count"] == 0
        assert store.get_artifact(artifact, 1) is not None

    def test_a_collectable_current_value_goes_and_a_pinned_one_stays(self, store):
        """A folder file no manifest names: its id's current value, collected on request."""
        loose = "nb_x_cell_c_var___file__" + "a" * 64
        pinned = "nb_x_cell_c_var___file__" + "b" * 64
        for artifact_id in (loose, pinned):
            self._ready(store, artifact_id, f"prov-{artifact_id}")
            self._last_used(store, artifact_id, 7200)
        store.retain(pinned, 1, kind="pin", holder="review")

        result = store.garbage_collect(collectable=[(loose, 1), (pinned, 1)], min_idle_seconds=3600)

        assert result["deleted_count"] == 1
        assert store.get_artifact(loose, 1) is None
        assert store.get_artifact(pinned, 1) is not None
        assert [v.id for v in store.list_versions_by_id_prefix("nb_x_")] == [pinned]

    def test_an_overtaken_version_goes_with_its_canonical(self, store):
        canonical = "0b6f2a4e-6d1a-4c0e-9b1e-2f8d6a3c1e04"
        overtaken = "0b6f2a4e-6d1a-4c0e-9b1e-2f8d6a3c1e05"
        for artifact_id in (canonical, overtaken):
            version = store.create_artifact(artifact_id, "prov-dup", _spec(), minted=True)
            store.write_blob(artifact_id, version, b"x" * 100)
            store.finalize_artifact(artifact_id, version, "{}", row_count=0, byte_size=100)
        # The canonical the older, as finalize leaves it: the cap stops right after it.
        self._last_used(store, canonical, 7200)
        self._last_used(store, overtaken, 3600)

        result = store.garbage_collect(max_bytes=50)

        assert result["deleted_count"] == 2
        assert store.get_artifact(canonical, 1) is None
        assert store.get_artifact(overtaken, 1) is None

    def test_deleting_a_canonical_hands_its_bytes_to_a_pinned_reader(self, store):
        for artifact_id in ("a1", "a2"):
            version = store.create_artifact(artifact_id, "prov-dup", _spec())
            store.write_blob(artifact_id, version, b"bytes")
            store.finalize_artifact(artifact_id, version, "{}", row_count=0, byte_size=5)
        store.retain("a2", 1, kind="pin", holder="review")

        assert store.delete_artifact("a1", 1)

        assert store.read_blob("a2", 1) == b"bytes"
        assert store.blob_exists("a2", 1)

    @pytest.mark.parametrize("hold", ["publish", "pin"])
    def test_deleting_a_canonical_whose_blob_is_gone_under_a_held_reader_refuses(self, store, hold):
        for artifact_id in ("a1", "a2"):
            version = store.create_artifact(artifact_id, "prov-dup", _spec())
            store.write_blob(artifact_id, version, b"bytes")
            store.finalize_artifact(artifact_id, version, "{}", row_count=0, byte_size=5)
        if hold == "publish":
            store.publish_artifact("a2", 1)
        else:
            store.retain("a2", 1, kind="pin", holder="review")
        store.blob_store.delete_blob("a1", 1)

        with pytest.raises(ValueError, match="whose blob is gone"):
            store.delete_artifact("a1", 1)

        assert store.get_artifact("a1", 1) is not None
        conn = store._get_connection()
        try:
            held = conn.execute(
                "SELECT state, superseded_by FROM artifact_versions WHERE id = ? AND version = 1",
                ("a2",),
            ).fetchone()
        finally:
            conn.close()
        assert (held["state"], held["superseded_by"]) == ("superseded", "a1@v=1")

    @pytest.mark.parametrize("raced", [1, 2])
    def test_a_name_landing_mid_sweep_skips_only_that_version(self, store, postgres_dsn, raced):
        """A failed DELETE aborts a Postgres transaction; without a savepoint the closing commit
        rolled back every row while their blobs were still deleted.
        """
        ids = [f"0b6f2a4e-6d1a-4c0e-9b1e-2f8d6a3c1e1{i}" for i in range(3)]
        for i, artifact_id in enumerate(ids):
            version = store.create_artifact(artifact_id, f"prov-race-{i}", _spec(), minted=True)
            store.write_blob(artifact_id, version, b"x" * 100)
            store.finalize_artifact(artifact_id, version, "{}", row_count=0, byte_size=100)
            self._last_used(store, artifact_id, 7200 - i)
        children = store._delete_versions_children

        def name_lands(conn, keys):
            # A raw insert: its foreign-key check does not wait on the claim, while
            # ``set_name`` takes the row FOR SHARE and would wait behind it.
            if (ids[raced], 1) in keys:
                with psycopg.connect(postgres_dsn) as other:
                    other.execute(
                        "INSERT INTO artifact_names (name, artifact_id, version, updated_at, "
                        "tenant) VALUES ('raced', %s, 1, 0, '')",
                        (ids[raced],),
                    )
            children(conn, keys)

        store._delete_versions_children = name_lands
        try:
            result = store.garbage_collect(max_idle_days=0)
        finally:
            store._delete_versions_children = children

        assert result["deleted_count"] == 2
        for i, artifact_id in enumerate(ids):
            assert (store.get_artifact(artifact_id, 1) is not None) == (i == raced)
            assert store.blob_store.blob_exists(artifact_id, 1) == (i == raced)

    def test_cleanup_failed_takes_a_failed_build_row_with_it(self, store, tmp_path):
        """The build row's foreign key refused deleting the failed version it references."""
        builds = BuildStore(tmp_path / "builds.sqlite", dialect=store.dialect)
        version = store.create_artifact("built", "prov-built", _spec())
        builds.create_build("build-1", "built", version, "exec@v1")
        builds.fail_build("build-1", "boom")
        store.fail_artifact("built", version)

        assert store.cleanup_failed(max_age_seconds=-10) == 1
        assert store.get_artifact("built", version) is None
        assert builds.get_build("build-1") is None

    def test_cleanup_failed_waits_for_a_requirement_being_written(self, store):
        """An edge's writer locks no row of its target, only the sweep's key shared: the
        batch takes that key exclusively, so it waits for the edge and then spares x."""
        store.fail_artifact("x", store.create_artifact("x", "prov-x", _spec()))
        store.create_artifact("y", "prov-y", _spec())
        written, commit = threading.Event(), threading.Event()

        def require() -> None:
            # As require_many writes it, held uncommitted until the batch has started.
            conn = store._get_connection()
            try:
                store._hold_off_sweeps(conn)
                store._write_requirements(conn, "y", 1, None, [("x", 1)])
                written.set()
                commit.wait(30)
                conn.commit()
            finally:
                conn.close()

        removed = {}
        requirer = threading.Thread(target=require)
        cleaner = threading.Thread(
            target=lambda: removed.update(n=store.cleanup_failed(max_age_seconds=-10))
        )
        requirer.start()
        try:
            assert written.wait(10)
            cleaner.start()
            until_it_waits(store, cleaner)
            assert cleaner.is_alive(), "the batch went ahead of the edge being written"
        finally:
            commit.set()
            requirer.join(10)
            if cleaner.ident is not None:  # started
                cleaner.join(10)
        assert not requirer.is_alive() and not cleaner.is_alive()

        assert removed == {"n": 0}
        assert store.get_artifact("x", 1).state == "failed"


class TestConnectionPool:
    """A bounded pool is only safe here because acquisition is re-entrant."""

    def test_reads_return_their_connection_without_a_pool_warning(self, store, caplog):
        """psycopg_pool warns and rolls back whenever a connection comes back mid-transaction,
        which every read did, burying real warnings under one per call.
        """
        version = store.create_artifact("warn-a", "warn-p", _spec())
        store.write_blob("warn-a", version, b"x")
        store.finalize_artifact("warn-a", version, "{}", row_count=0, byte_size=1)

        with caplog.at_level(logging.WARNING, logger="psycopg.pool"):
            store.get_artifact("warn-a", version)
            store.get_latest_version("warn-a")
            store.find_by_provenance("warn-p")
            store.read_blob("warn-a", version)
            store.list_artifacts()
            store.stats()

        assert [r.getMessage() for r in caplog.records if r.name.startswith("psycopg")] == []

    def test_nested_acquisition_reuses_one_pooled_connection(self, postgres_dsn):
        dialect = PostgresDialect(postgres_dsn)
        try:
            outer = dialect.connect()
            inner = dialect.connect()
            try:
                # Same underlying connection, so the nested call cannot be
                # waiting on the pool for a second one.
                assert outer._inner is inner._inner
            finally:
                inner.close()
                # Released only by the outermost holder.
                assert dialect._local.lease.depth == 1
                outer.close()
                assert dialect._local.lease is None
        finally:
            dialect.close()

    def test_more_threads_than_pool_slots_still_complete(self, postgres_dsn, tmp_path):
        # The deadlock this guards: ArtifactStore acquires two deep in six
        # places, so without re-entrancy max_size threads each holding one and
        # waiting for a second block until the pool timeout. With max_size=2
        # and 8 threads doing nested work, that is unmissable.
        dialect = PostgresDialect(postgres_dsn, max_size=2)
        try:
            conn = dialect.connect()
            _drop_ledger(conn)
            conn.commit()
            conn.close()

            store = ArtifactStore(tmp_path / "pool", dialect=dialect)
            errors: list[Exception] = []
            done: list[int] = []
            barrier = threading.Barrier(8)

            def work(i: int) -> None:
                try:
                    barrier.wait(timeout=30)
                    for round_ in range(3):
                        aid = f"a{i}-{round_}"
                        version = store.create_artifact(aid, f"prov-{i}-{round_}", _spec())
                        store.write_blob(aid, version, b"b")
                        # finalize_artifact evaluates `return self.get_artifact(...)`
                        # inside its try, so the outer connection is still held.
                        store.finalize_artifact(aid, version, "{}", row_count=1, byte_size=1)
                    done.append(i)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                # Generous but finite: a deadlock shows up as a thread that
                # never finishes, not as an exception.
                thread.join(timeout=90)

            assert [t for t in threads if t.is_alive()] == [], "threads deadlocked on the pool"
            assert errors == []
            assert sorted(done) == list(range(8))
        finally:
            dialect.close()

    async def test_every_thread_token_and_the_loop_hold_a_connection_at_once(self, store):
        # The server's offloads borrow from anyio's default limiter, and the event loop still
        # calls the store inline. With every token and the loop holding a connection, none of
        # them may be left waiting on the pool (and failing with PoolTimeout).
        dialect = store.dialect
        anyio.to_thread.current_default_thread_limiter().total_tokens = SERVER_THREAD_LIMIT
        release = threading.Event()
        all_holding = threading.Event()
        holding: list[int] = []
        lock = threading.Lock()

        def hold_a_connection() -> None:
            try:
                conn = dialect.connect()
            except Exception:
                # Ends the wait at once; gathering the tasks raises this failure.
                all_holding.set()
                raise
            try:
                conn.execute("SELECT 1").fetchone()
                with lock:
                    holding.append(1)
                    if len(holding) == SERVER_THREAD_LIMIT:
                        all_holding.set()
                # A guard, so a broken pool fails the test rather than hanging it.
                release.wait(timeout=60)
            finally:
                conn.close()

        on_the_loop = dialect.connect()
        try:
            on_the_loop.execute("SELECT 1").fetchone()
            tasks = [
                asyncio.ensure_future(anyio.to_thread.run_sync(hold_a_connection))
                for _ in range(SERVER_THREAD_LIMIT)
            ]
            try:
                # Waits in the default executor, outside the limiter the holders fill.
                assert await asyncio.to_thread(all_holding.wait, 60), (
                    f"only {len(holding)} of {SERVER_THREAD_LIMIT} threads got a connection"
                )
            finally:
                release.set()
                await asyncio.gather(*tasks)
        finally:
            on_the_loop.close()

    def test_releasing_after_close_does_not_resurrect_a_pool(self, postgres_dsn):
        # Releasing a still-checked-out connection after close() must not rebuild the
        # pool through _get_pool(): that opens fresh sockets and then raises "can't return
        # connection to pool 'pool-2', it comes from 'pool-1'".
        dialect = PostgresDialect(postgres_dsn)
        conn = dialect.connect()
        conn.execute("SELECT 1").fetchone()
        dialect.close()

        conn.close()  # must dispose the connection, not rebuild the pool
        assert dialect._pool is None

    def test_close_is_terminal(self, postgres_dsn):
        # A closed dialect quietly reopening defeats the connection bound that
        # close() exists to enforce.
        dialect = PostgresDialect(postgres_dsn)
        dialect.connect().close()
        dialect.close()

        with pytest.raises(RuntimeError, match="closed"):
            dialect.connect()

    def test_a_release_from_a_non_owning_thread_releases(self, postgres_dsn):
        # A release from a thread that never acquired must not raise AttributeError or
        # putconn(None); it returns the owner's lease to the pool.
        dialect = PostgresDialect(postgres_dsn)
        try:
            conn = dialect.connect()
            errors: list[Exception] = []

            def release_elsewhere() -> None:
                try:
                    conn.close()
                except Exception as exc:  # noqa: BLE001 - recorded, then asserted
                    errors.append(exc)

            thread = threading.Thread(target=release_elsewhere)
            thread.start()
            thread.join()

            assert errors == []
            assert dialect._local.lease.depth == 0
        finally:
            dialect.close()

    def test_pool_is_not_opened_until_something_queries(self, postgres_dsn):
        # Constructing a dialect must cost no sockets; the config factory and
        # every test fixture build them freely.
        dialect = PostgresDialect(postgres_dsn)
        assert dialect._pool is None
        try:
            dialect.connect().close()
            assert dialect._pool is not None
        finally:
            dialect.close()


class TestBuildStoreSharesTheBackend:
    """Build rows live in the artifact store's database, so they follow it.

    On a node-local SQLite file, a build claimed on one node would be invisible to ``GET
    /v1/builds/{id}`` on another.
    """

    def test_build_created_on_one_node_is_visible_on_another(self, postgres_dsn, tmp_path):
        dialect_a = PostgresDialect(postgres_dsn)
        dialect_b = PostgresDialect(postgres_dsn)
        try:
            conn = dialect_a.connect()
            _drop_ledger(conn)
            conn.commit()
            conn.close()

            # The artifact store first: artifact_builds has a FOREIGN KEY to
            # artifact_versions, and Postgres requires the referenced table at CREATE time and
            # enforces it on insert (SQLite never turns foreign_keys on). The server's call
            # sites build the artifact store first for this reason.
            store_a = ArtifactStore(tmp_path / "a", dialect=dialect_a)
            version = store_a.create_artifact("art-1", "prov-1", _spec())

            node_a = BuildStore(tmp_path / "a.sqlite", dialect=dialect_a)
            node_b = BuildStore(tmp_path / "b.sqlite", dialect=dialect_b)

            build_id = "build-cross-node"
            node_a.create_build(
                build_id=build_id,
                artifact_id="art-1",
                version=version,
                executor_ref="duckdb_sql_v1",
            )
            # The node that did not create it can still see it.
            seen = node_b.get_build(build_id)
            assert seen is not None
            assert seen.artifact_id == "art-1"

            # And a claim made on B is observed by A.
            assert node_b.start_build(build_id) is True
            assert node_a.get_build(build_id).state == "building"

            # No SQLite file was created for either node.
            assert not (tmp_path / "a.sqlite").exists()
            assert not (tmp_path / "b.sqlite").exists()
        finally:
            dialect_a.close()
            dialect_b.close()

    def test_console_left_by_one_node_is_taken_by_the_other(self, postgres_dsn, tmp_path):
        """A remote cell's console chunk can land on a node that did not dispatch it."""
        dialect_a = PostgresDialect(postgres_dsn)
        dialect_b = PostgresDialect(postgres_dsn)
        try:
            conn = dialect_a.connect()
            _drop_ledger(conn)
            conn.commit()
            conn.close()

            version = ArtifactStore(tmp_path / "a", dialect=dialect_a).create_artifact(
                "art-c", "prov-c", _spec()
            )
            node_a = BuildStore(tmp_path / "a.sqlite", dialect=dialect_a)
            node_b = BuildStore(tmp_path / "b.sqlite", dialect=dialect_b)
            node_a.create_build(
                build_id="b-c", artifact_id="art-c", version=version, executor_ref="x"
            )
            node_a.start_build("b-c")

            assert node_b.append_console_chunk("b-c", "stdout", 1, "epoch 2\n")
            assert node_b.append_console_chunk("b-c", "stdout", 0, "epoch 1\n")
            assert not node_b.append_console_chunk("b-c", "stdout", 0, "epoch 1\n")
            assert not node_b.append_console_chunk("missing", "stdout", 0, "stray\n")

            assert node_a.take_console_chunks("b-c") == [
                ("stdout", 0, "epoch 1\n"),
                ("stdout", 1, "epoch 2\n"),
            ]
            assert node_a.take_console_chunks("b-c") == []
            node_b.append_console_chunk("b-c", "stderr", 0, "late\n")
            node_a.delete_console_chunks("b-c")
            assert node_a.take_console_chunks("b-c") == []
        finally:
            dialect_a.close()
            dialect_b.close()

    def test_the_runner_picks_a_fair_share_per_tenant(self, postgres_dsn, tmp_path):
        """The window query runs on Postgres too: per tenant, without external builds."""
        dialect = PostgresDialect(postgres_dsn)
        try:
            conn = dialect.connect()
            _drop_ledger(conn)
            conn.commit()
            conn.close()

            artifacts = ArtifactStore(tmp_path / "a", dialect=dialect)
            created = iter(range(1000, 2000))
            builds = BuildStore(
                tmp_path / "x.sqlite", dialect=dialect, clock=lambda: float(next(created))
            )

            def queue(build_id, tenant, params=None, dispatch="runner"):
                version = artifacts.create_artifact(build_id, f"prov-{build_id}", _spec())
                builds.create_build(
                    build_id=build_id,
                    artifact_id=build_id,
                    version=version,
                    executor_ref="x",
                    tenant_id=tenant,
                    params=params,
                    dispatch=dispatch,
                )

            queue("external", "busy", dispatch="external")
            queue("marked", "busy", params={"_dispatch_mode": "external"})
            # ``_`` in the mark is literal, not LIKE's any-one-character.
            queue("lookalike", "other", params={"xdispatch_mode": "external"})
            for i in range(4):
                queue(f"busy-{i}", "busy")
            queue("quiet-0", "quiet")

            listed = builds.list_runnable_builds(limit=50, per_tenant=2)

            assert [b.build_id for b in listed] == ["marked", "lookalike", "busy-0", "quiet-0"]

            # A database from before the column: the mark becomes the column, once.
            conn = dialect.connect()
            conn.execute("ALTER TABLE artifact_builds DROP COLUMN dispatch")
            conn.commit()
            conn.close()
            reopened = BuildStore(tmp_path / "x.sqlite", dialect=dialect)

            assert reopened.get_build("marked").dispatch == "external"
            assert reopened.get_build("lookalike").dispatch == "runner"
            # The drop reset "external" too; only the mark survives, which is the point.
            listed = reopened.list_runnable_builds(limit=50, per_tenant=2)
            assert "marked" not in [b.build_id for b in listed]
            assert "lookalike" in [b.build_id for b in listed]
        finally:
            dialect.close()

    def test_an_attempt_principal_is_added_to_an_older_database(self, postgres_dsn, tmp_path):
        """The column add runs under the schema lock on Postgres; the row then carries it."""
        dialect = PostgresDialect(postgres_dsn)
        try:
            conn = dialect.connect()
            _drop_ledger(conn)
            conn.commit()
            conn.close()

            artifacts = ArtifactStore(tmp_path / "a", dialect=dialect)
            builds = BuildStore(tmp_path / "x.sqlite", dialect=dialect)
            version = artifacts.create_artifact("art", "prov-art", _spec())
            builds.create_build(build_id="b", artifact_id="art", version=version, executor_ref="x")

            conn = dialect.connect()
            conn.execute("ALTER TABLE build_attempts DROP COLUMN principal")
            conn.commit()
            conn.close()
            reopened = BuildStore(tmp_path / "x.sqlite", dialect=dialect)

            assert reopened.open_attempt("b", "a1", writable_until=1e12, principal="user:alice")
            assert reopened.get_attempt("b", "a1").principal == "user:alice"
        finally:
            dialect.close()

    def test_attempts_opened_at_and_the_lineage_indexes_reach_an_older_database(
        self, postgres_dsn, tmp_path
    ):
        indexes = {"idx_build_executor", "idx_attempt_resumed_from"}

        def present(conn) -> set[str]:
            rows = conn.execute("SELECT indexname FROM pg_indexes").fetchall()
            return {row["indexname"] for row in rows} & indexes

        dialect = PostgresDialect(postgres_dsn)
        try:
            conn = dialect.connect()
            _drop_ledger(conn)
            conn.commit()
            conn.close()

            artifacts = ArtifactStore(tmp_path / "a", dialect=dialect)
            builds = BuildStore(tmp_path / "x.sqlite", dialect=dialect)
            version = artifacts.create_artifact("art", "prov-art", _spec())
            builds.create_build(build_id="b", artifact_id="art", version=version, executor_ref="x")

            conn = dialect.connect()
            assert present(conn) == indexes
            for index in indexes:
                conn.execute(f"DROP INDEX {index}")
            conn.execute("ALTER TABLE build_attempts DROP COLUMN opened_at")
            conn.commit()
            conn.close()
            reopened = BuildStore(tmp_path / "x.sqlite", dialect=dialect)

            before = reopened.now()  # the database's clock, which writes opened_at
            assert reopened.open_attempt("b", "a1", writable_until=1e12)
            # To the second: a single-precision column would round it by a minute.
            assert before <= reopened.get_attempt("b", "a1").opened_at <= reopened.now()
            conn = dialect.connect()
            [column] = conn.execute(
                "SELECT data_type FROM information_schema.columns "
                "WHERE table_name = 'build_attempts' AND column_name = 'opened_at'"
            ).fetchall()
            conn.close()
            assert column["data_type"] == "double precision"
            # A row from before the column comes first, though Postgres sorts NULL last.
            reopened.record_attempt("b", "art", version, "a0", writable_until=1e12)
            conn = dialect.connect()
            conn.execute("UPDATE build_attempts SET opened_at = NULL WHERE attempt = 'a0'")
            conn.commit()
            conn.close()
            assert [a.attempt for a in reopened.attempts_of("b")] == ["a0", "a1"]
            conn = dialect.connect()
            assert present(conn) == indexes
            conn.close()
        finally:
            dialect.close()

    def test_the_attempt_fence_reaches_an_older_database(self, postgres_dsn, tmp_path):
        now = [1_700_000_000.0]
        dialect = PostgresDialect(postgres_dsn)
        try:
            conn = dialect.connect()
            _drop_ledger(conn)
            conn.commit()
            conn.close()

            artifacts = ArtifactStore(tmp_path / "a", dialect=dialect)
            BuildStore(tmp_path / "x.sqlite", dialect=dialect)
            conn = dialect.connect()
            conn.execute("ALTER TABLE build_attempts DROP COLUMN fenced_at")
            conn.commit()
            conn.close()
            builds = BuildStore(tmp_path / "x.sqlite", dialect=dialect, clock=lambda: now[0])
            version = artifacts.create_artifact("art", "prov-art", _spec())
            builds.create_build(build_id="b", artifact_id="art", version=version, executor_ref="x")

            assert builds.open_attempt("b", "a1", writable_until=now[0] + 3600)
            now[0] += 61
            assert builds.open_attempt("b", "a2", writable_until=now[0] + 3600)
            now[0] += 61
            assert not builds.open_attempt("b", "a1", writable_until=now[0] + 3600)
            conn = dialect.connect()
            [column] = conn.execute(
                "SELECT data_type FROM information_schema.columns "
                "WHERE table_name = 'build_attempts' AND column_name = 'fenced_at'"
            ).fetchall()
            conn.close()
            assert column["data_type"] == "double precision"
        finally:
            dialect.close()

    def test_a_fail_fenced_on_a_claim_needs_that_exact_claim(self, postgres_dsn, tmp_path):
        """The deadline read back from the row matches the one the fence sends."""
        dialect = PostgresDialect(postgres_dsn)
        try:
            conn = dialect.connect()
            _drop_ledger(conn)
            conn.commit()
            conn.close()

            version = ArtifactStore(tmp_path / "w", dialect=dialect).create_artifact(
                "art-f", "prov-f", _spec()
            )
            store = BuildStore(tmp_path / "x.sqlite", dialect=dialect)
            store.create_build(
                build_id="b-f", artifact_id="art-f", version=version, executor_ref="x"
            )
            assert store.claim_build("b-f", "external:manifest", 60.0)
            stale = store.get_build("b-f").lease_expires_at
            assert store.renew_lease("b-f", "external:manifest", 120.0)
            current = store.get_build("b-f").lease_expires_at

            assert not store.fail_build(
                "b-f", "bad", lease_owner="external:manifest", lease_expires_at=stale
            )
            assert store.get_build("b-f").state == "building"
            assert store.fail_build(
                "b-f", "bad", lease_owner="external:manifest", lease_expires_at=current
            )
            assert store.get_build("b-f").state == "failed"
        finally:
            dialect.close()

    def test_build_columns_survive_postgres_widths(self, postgres_dsn, tmp_path):
        # Same INTEGER/REAL traps as the artifact store: byte counts are
        # INTEGER and timestamps are REAL in the shared schema.
        dialect = PostgresDialect(postgres_dsn)
        try:
            conn = dialect.connect()
            _drop_ledger(conn)
            conn.commit()
            conn.close()

            artifacts = ArtifactStore(tmp_path / "w", dialect=dialect)
            version = artifacts.create_artifact("big", "prov-big", _spec())

            store = BuildStore(tmp_path / "x.sqlite", dialect=dialect)
            before = store.now()  # the database's clock, which writes created_at
            build_id = "build-widths"
            store.create_build(
                build_id=build_id,
                artifact_id="big",
                version=version,
                executor_ref="duckdb_sql_v1",
            )
            store.start_build(build_id)
            store.complete_build(build_id, output_byte_count=3 * 1024**3)
            after = store.now()

            build = store.get_build(build_id)
            assert build.output_byte_count == 3 * 1024**3
            assert before <= build.created_at <= after
        finally:
            dialect.close()


class TestTheAttemptLedgerOnPostgres:
    """``build_attempts`` is created apart from ``artifact_builds``, so an existing database gains
    it, and deadlines keep sub-second precision (REAL would round them to minutes).
    """

    def test_an_existing_database_gains_the_ledger(self, postgres_dsn, tmp_path):
        dialect = PostgresDialect(postgres_dsn)
        try:
            conn = dialect.connect()
            _drop_ledger(conn)
            conn.commit()
            conn.close()

            artifacts = ArtifactStore(tmp_path / "w", dialect=dialect)
            version = artifacts.create_artifact("att", "prov-att", _spec())
            BuildStore(tmp_path / "x.sqlite", dialect=dialect)

            # A database from before the ledger: builds, but no attempts.
            conn = dialect.connect()
            conn.executescript("DROP TABLE build_attempts;")
            conn.commit()
            conn.close()

            store = BuildStore(tmp_path / "x.sqlite", dialect=dialect)
            store.create_build(
                build_id="b-att", artifact_id="att", version=version, executor_ref="x"
            )
            deadline = time.time() - 0.25
            store.record_attempt("b-att", "att", version, "ab" * 16, writable_until=deadline)
            store.record_attempt("b-att", "att", version, "ab" * 16, writable_until=deadline - 60)
            store.start_build("b-att")
            assert store.fail_build("b-att", "gave up")

            assert store.settled_attempts() == [("b-att", "att", version, "ab" * 16, False)]
            conn = dialect.connect()
            kept = conn.execute("SELECT writable_until FROM build_attempts").fetchone()
            conn.close()
            assert kept["writable_until"] == pytest.approx(deadline, abs=1e-3)

            store.forget_attempt("b-att", "ab" * 16)
            assert store.settled_attempts() == []
        finally:
            dialect.close()


class TestOneOpenExecutionOnPostgres:
    """``open_build`` checks for an open build under the computation's lock, so an open that
    waited on another's sees the build it committed."""

    def test_an_open_that_waited_returns_the_build_the_holder_opened(self, store, monkeypatch):
        builds = BuildStore(store.db_path, dialect=store.dialect)
        key = hashlib.sha256(secrets.token_bytes(16)).hexdigest()
        inserted, release = threading.Event(), threading.Event()
        insert = vestigo.build_store._insert_build

        def inserting(conn, build):
            insert(conn, build)
            if build.build_id == holder_id:
                inserted.set()
                assert release.wait(30)

        monkeypatch.setattr(vestigo.build_store, "_insert_build", inserting)
        outcomes: dict[str, str] = {}

        holder_id, waiter_id = secrets.token_hex(16), secrets.token_hex(16)
        # Created first, so the waiter's only wait is open_build's.
        versions = {
            build_id: store.create_artifact(f"run-{build_id}", f"prov-{build_id}", _spec())
            for build_id in (holder_id, waiter_id)
        }

        def opening(build_id: str) -> None:
            opened = builds.open_build(
                build_id,
                f"run-{build_id}",
                versions[build_id],
                "a1",
                computation_key=key,
                executor_ref="x",
                writable_until=time.time() + 3600,
            )
            outcomes[build_id] = opened.build_id

        # Each on its own thread: connections are shared per thread.
        holder = threading.Thread(target=opening, args=(holder_id,))
        holder.start()
        assert inserted.wait(30)
        waiter = threading.Thread(target=opening, args=(waiter_id,))
        waiter.start()
        until_it_waits(store, waiter)
        release.set()
        holder.join(30)
        waiter.join(30)

        assert outcomes == {holder_id: holder_id, waiter_id: holder_id}
        assert builds.get_build(waiter_id) is None


class TestTimestampPrecision:
    """The REAL-vs-DOUBLE PRECISION trap, checked against a live server."""

    def test_created_at_keeps_sub_second_resolution(self, store):
        before = time.time()
        version = store.create_artifact("a1", "prov-1", _spec())
        after = time.time()

        artifact = store.get_artifact("a1", version)
        assert artifact is not None
        # Under a single-precision column this lands seconds-to-minutes away
        # from the true value, so the window would not hold.
        assert before <= artifact.created_at <= after


class TestWriterSerialization:
    """What replaced BEGIN IMMEDIATE."""

    def test_lock_id_is_stable_and_in_range(self):
        # Recomputed on every call site; drift would silently stop serializing.
        assert advisory_lock_id("a1") == advisory_lock_id("a1")
        assert advisory_lock_id("a1") != advisory_lock_id("a2")
        assert -(2**63) <= advisory_lock_id("a1") < 2**63

    def test_concurrent_creates_get_distinct_versions(self, store):
        # The bug the lock exists to prevent: two writers both read MAX=N and
        # collide on the (id, version) primary key. Without serialization this
        # raises or duplicates; with it every writer gets its own version.
        versions: list[int] = []
        errors: list[Exception] = []
        barrier = threading.Barrier(8)

        def create(i: int) -> None:
            try:
                barrier.wait(timeout=30)
                versions.append(store.create_artifact("contended", f"prov-{i}", _spec()))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=create, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert errors == []
        assert sorted(versions) == list(range(1, 9))

    def test_an_events_follower_never_skips_an_event_that_commits_late(self, store):
        """``seq`` is drawn at insert: a writer that inserts first and commits last was skipped.

        The follower saw the later writer's event, advanced its cursor past the earlier ``seq``,
        and never got the earlier event once it committed.
        """
        version = store.create_artifact("m1", "prov-m1", _spec())
        store.write_blob("m1", version, b"bytes")
        store.finalize_artifact("m1", version, "{}", row_count=0, byte_size=0)

        inserted, release = threading.Event(), threading.Event()

        def slow_writer() -> None:
            # Its own thread: connections are shared per thread, so a commit elsewhere on this
            # thread would commit this insert too.
            conn = store._get_connection()
            try:
                store._audit_in_connection(conn, action="name_set", name="slow")
                inserted.set()
                assert release.wait(30)
                conn.commit()
            finally:
                conn.close()

        slow = threading.Thread(target=slow_writer)
        slow.start()
        assert inserted.wait(30)
        tagging = threading.Thread(target=store.set_tag, args=("m1", version, "k", "v"))
        tagging.start()
        probe = store._get_connection()
        try:
            # Until the tag writer waits behind the slow one (or, unserialized, has committed).
            while tagging.is_alive():
                row = probe.execute(
                    "SELECT count(*) AS n FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
                ).fetchone()
                probe.commit()
                if row["n"]:
                    break
                tagging.join(timeout=0.05)
        finally:
            probe.close()
        seen = store.read_events()
        cursor = seen[-1]["seq"] if seen else 0
        release.set()
        slow.join()
        tagging.join()

        later = store.read_events(since=cursor)
        assert sorted(e["action"] for e in seen + later) == ["name_set", "tag_set"]

    def test_deleting_an_artifact_while_its_name_is_deleted_does_not_deadlock(self, store):
        """Delete took the audit lock after deleting the name rows; ``delete_name`` the reverse.

        Each then waited on the lock the other held, and Postgres aborted one of them.
        """
        version = store.create_artifact("d1", "prov-d1", _spec())
        store.write_blob("d1", version, b"bytes")
        store.finalize_artifact("d1", version, "{}", row_count=0, byte_size=0)
        store.set_name("current", "d1", version)
        store.set_alias("current", "prod", "d1", version)

        locked, release = threading.Event(), threading.Event()
        errors: list[BaseException] = []

        def name_deleter() -> None:
            # delete_name's order: the audit lock, then the name row.
            conn = store._get_connection()
            try:
                store._serialize_audit(conn)
                locked.set()
                assert release.wait(30)
                conn.execute("DELETE FROM artifact_names WHERE name = ?", ("current",))
                store._audit_in_connection(conn, action="name_delete", name="current")
                conn.commit()
            except BaseException as exc:
                errors.append(exc)
            finally:
                conn.close()

        def artifact_deleter() -> None:
            try:
                store.delete_artifact("d1", version)
            except BaseException as exc:
                errors.append(exc)

        names = threading.Thread(target=name_deleter)
        names.start()
        assert locked.wait(30)
        deleting = threading.Thread(target=artifact_deleter)
        deleting.start()
        probe = store._get_connection()
        try:
            # Until the artifact delete waits on the audit lock the name deleter holds.
            while deleting.is_alive():
                row = probe.execute(
                    "SELECT count(*) AS n FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
                ).fetchone()
                probe.commit()
                if row["n"]:
                    break
                deleting.join(timeout=0.05)
        finally:
            probe.close()
        release.set()
        names.join()
        deleting.join()

        assert errors == []
        assert store.get_artifact("d1", version) is None

    def test_deleting_a_version_while_a_hit_names_it_does_not_deadlock(self, store, monkeypatch):
        """A hit holds the version's row and then takes the audit lock to name it; delete took
        the audit lock and then the row. Each waited on the other and Postgres aborted one."""
        version = store.create_artifact("h1", "prov-h1", _spec())
        store.write_blob("h1", version, b"bytes")
        store.finalize_artifact("h1", version, "{}", row_count=0, byte_size=0)

        holding_row, release = threading.Event(), threading.Event()
        errors: list[BaseException] = []
        set_name = store._set_name_in_connection

        def naming_after_the_row_lock(conn, *args, **kwargs):
            holding_row.set()
            assert release.wait(30)
            return set_name(conn, *args, **kwargs)

        monkeypatch.setattr(store, "_set_name_in_connection", naming_after_the_row_lock)

        def hit() -> None:
            try:
                store.find_ready_and_set_name("prov-h1", "latest")
            except BaseException as exc:
                errors.append(exc)

        def delete() -> None:
            try:
                store.delete_artifact("h1", version)
            except BaseException as exc:
                errors.append(exc)

        hitting = threading.Thread(target=hit)
        hitting.start()
        assert holding_row.wait(30)
        deleting = threading.Thread(target=delete)
        deleting.start()
        probe = store._get_connection()
        try:
            # Until the delete waits on a lock the hit holds.
            while deleting.is_alive():
                row = probe.execute(
                    "SELECT count(*) AS n FROM pg_locks WHERE NOT granted"
                ).fetchone()
                probe.commit()
                if row["n"]:
                    break
                deleting.join(timeout=0.05)
        finally:
            probe.close()
        release.set()
        hitting.join()
        deleting.join()

        assert errors == []
        assert store.get_artifact("h1", version) is None

    def test_accepting_a_release_while_a_hit_names_its_holder_does_not_deadlock(
        self, store, monkeypatch
    ):
        """A hit holds the holder's row and then takes the audit lock to name it; an audited
        acceptance took the audit lock and then superseded the holder. Each waited on the
        other and Postgres aborted one."""
        held = store.create_artifact("held", "prov-out", _spec())
        store.write_blob("held", held, b"bytes")
        store.finalize_artifact("held", held, "{}", row_count=0, byte_size=0)
        builds = BuildStore(store.db_path, dialect=store.dialect)
        releases = ReleaseStore(store, builds)
        target = store.create_artifact("target", "prov-run", _spec())
        builds.create_build("b1", "target", target, executor_ref="x@v1", computation_key="k")
        assert builds.open_attempt(
            "b1", "a1", writable_until=time.time() + 3600, lease_owner="runner-1"
        )
        release = releases.prepare("b1", "a1", "checkpoint")
        out = store.create_artifact("out", "prov-out", _spec(), release_id=release.release_id)
        store.write_blob("out", out, b"w")
        staged = StagedVersion("out", out, "{}", None, 1, hashlib.sha256(b"w").hexdigest())

        holding_row, release_hit = threading.Event(), threading.Event()
        errors: list[BaseException] = []
        set_name = store._set_name_in_connection

        def naming_after_the_row_lock(conn, *args, **kwargs):
            holding_row.set()
            assert release_hit.wait(30)
            return set_name(conn, *args, **kwargs)

        monkeypatch.setattr(store, "_set_name_in_connection", naming_after_the_row_lock)

        def hit() -> None:
            try:
                store.find_ready_and_set_name("prov-out", "latest")
            except BaseException as exc:
                errors.append(exc)

        def accept() -> None:
            try:
                releases.accept(
                    release.release_id,
                    [staged],
                    [InsertAuditEvent(AuditEvent("release.accept", "alice"))],
                )
            except BaseException as exc:
                errors.append(exc)

        hitting = threading.Thread(target=hit)
        hitting.start()
        assert holding_row.wait(30)
        accepting = threading.Thread(target=accept)
        accepting.start()
        until_it_waits(store, accepting)
        release_hit.set()
        hitting.join()
        accepting.join()

        assert errors == []
        assert store.get_artifact("held", held).state == "superseded"
        assert releases.get(release.release_id).state == "accepted"

    def test_a_final_release_failing_its_placeholder_while_it_is_deleted_does_not_deadlock(
        self, store, monkeypatch
    ):
        """A final release with no outputs fails its build's placeholder row. It did so
        after an audited operation took the audit lock, while a delete of the placeholder
        holds its row and then waits for that lock."""
        builds = BuildStore(store.db_path, dialect=store.dialect)
        releases = ReleaseStore(store, builds)
        target = store.create_artifact("target", "prov-run", _spec())
        builds.create_build("b1", "target", target, executor_ref="x@v1", computation_key="k")
        assert builds.open_attempt(
            "b1", "a1", writable_until=time.time() + 3600, lease_owner="runner-1"
        )
        release = releases.prepare("b1", "a1", "final")

        audited, release_accept = threading.Event(), threading.Event()
        errors: list[BaseException] = []
        run = releases._run

        def pausing_after_the_audit_lock(*args, **kwargs):
            run(*args, **kwargs)
            audited.set()
            assert release_accept.wait(30)

        monkeypatch.setattr(releases, "_run", pausing_after_the_audit_lock)

        def accept() -> None:
            try:
                releases.accept(
                    release.release_id,
                    [],
                    [InsertAuditEvent(AuditEvent("release.accept", "alice"))],
                )
            except BaseException as exc:
                errors.append(exc)

        def delete() -> None:
            try:
                store.delete_artifact("target", target)
            except BaseException as exc:
                errors.append(exc)

        accepting = threading.Thread(target=accept)
        accepting.start()
        assert audited.wait(30)
        deleting = threading.Thread(target=delete)
        deleting.start()
        until_it_waits(store, deleting)
        release_accept.set()
        accepting.join()
        deleting.join()

        assert errors == []
        assert releases.get(release.release_id).state == "accepted"

    def test_duplicate_provenance_finalize_is_idempotent(self, store):
        # The second finalize finds the first by provenance before it writes and
        # returns it; the index's rejection is TestProvenanceRaces' case.
        first = store.create_artifact("a1", "same-prov", _spec())
        store.write_blob("a1", first, b"bytes")
        store.finalize_artifact("a1", first, "{}", row_count=0, byte_size=0)

        second = store.create_artifact("a2", "same-prov", _spec())
        result = store.finalize_artifact("a2", second, "{}", row_count=0, byte_size=0)

        assert result is not None
        found = store.find_by_provenance("same-prov")
        assert found is not None

    def test_an_abandon_during_an_acceptance_waits_for_it(self, store, monkeypatch):
        """An acceptance read the release unsettled under the build's key; an abandon,
        under none, settled it and answered True, and the acceptance then overwrote it."""
        builds = BuildStore(store.db_path, dialect=store.dialect)
        releases = ReleaseStore(store, builds)
        target = store.create_artifact("target", "prov-run", _spec())
        builds.create_build("b1", "target", target, executor_ref="x@v1", computation_key="k")
        assert builds.open_attempt(
            "b1", "a1", writable_until=time.time() + 3600, lease_owner="runner-1"
        )
        release = releases.prepare("b1", "a1", "final")

        checking, release_accept = threading.Event(), threading.Event()
        errors: list[BaseException] = []
        abandoned: list[bool] = []
        check_outputs = releases._check_outputs

        def pausing_under_the_build_key(*args, **kwargs):
            checking.set()
            assert release_accept.wait(30)
            return check_outputs(*args, **kwargs)

        monkeypatch.setattr(releases, "_check_outputs", pausing_under_the_build_key)

        def accept() -> None:
            try:
                releases.accept(release.release_id, [], [])
            except BaseException as exc:
                errors.append(exc)

        def abandon() -> None:
            try:
                abandoned.append(releases.abandon(release.release_id, "a1"))
            except BaseException as exc:
                errors.append(exc)

        accepting = threading.Thread(target=accept)
        accepting.start()
        assert checking.wait(30)
        abandoning = threading.Thread(target=abandon)
        abandoning.start()
        until_it_waits(store, abandoning)
        release_accept.set()
        accepting.join()
        abandoning.join()

        assert errors == []
        assert releases.get(release.release_id).state == "accepted"
        assert abandoned == [False]


class TestSchemaMigrations:
    """Evolving a Postgres store that already holds data.

    ``_init_schema`` must carry new columns to a deployed database, not only to fresh ones.
    """

    def test_a_fresh_database_is_stamped_and_complete(self, store):
        conn = store._get_connection()
        try:
            version = conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()["v"]
            has_column = conn.execute(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_name = 'artifact_versions' AND column_name = 'content_sha256'"
            ).fetchone()
        finally:
            conn.close()

        assert version == _LATEST_SCHEMA_VERSION
        assert has_column is not None

    def test_an_existing_database_is_carried_forward(self, postgres_dsn, tmp_path, store):
        """A new column reaches a store that already has rows."""
        version = store.create_artifact("keeper", "prov-keep", _spec())
        store.write_blob("keeper", version, b"bytes")
        store.finalize_artifact("keeper", version, schema_json="", row_count=1, byte_size=1)

        # Rewind to a pre-migration database that still holds its rows.
        conn = store._get_connection()
        try:
            conn.execute("DROP TABLE schema_version")
            conn.execute("ALTER TABLE artifact_versions DROP COLUMN content_sha256")
            conn.commit()
        finally:
            conn.close()

        dialect = PostgresDialect(postgres_dsn)
        try:
            reopened = ArtifactStore(tmp_path / "artifacts", dialect=dialect)

            conn = reopened._get_connection()
            try:
                stamped = conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()[
                    "v"
                ]
                has_column = conn.execute(
                    "SELECT 1 FROM information_schema.columns "
                    "WHERE table_name = 'artifact_versions' AND column_name = 'content_sha256'"
                ).fetchone()
            finally:
                conn.close()

            assert has_column is not None, "the migration never reached an existing database"
            assert stamped == _LATEST_SCHEMA_VERSION
            assert reopened.get_artifact("keeper", version) is not None, "rows must survive"
        finally:
            dialect.close()

    def test_existing_publication_tokens_are_hashed_and_still_resolve(
        self, postgres_dsn, tmp_path, store
    ):
        version = store.create_artifact("fig", "prov-fig", _spec())
        with store.open_blob_writer("fig", version) as writer:
            writer.write(b"figure bytes")
        store.finalize_artifact("fig", version, schema_json="", row_count=1, byte_size=12)
        publication = store.publish_artifact("fig", version, title="Figure")

        # Back to a store from before the hashing migration: raw tokens in the row and audit.
        conn = store._get_connection()
        try:
            conn.execute(
                "UPDATE artifact_publications SET token = ? WHERE token = ?",
                (publication.token, publication.id),
            )
            conn.execute(
                "UPDATE registry_audit SET value = ? WHERE value = ?",
                (publication.token, publication.id),
            )
            conn.execute("DELETE FROM schema_version WHERE version >= 8")
            conn.commit()
        finally:
            conn.close()
        assert store.get_publication(publication.token) is None

        dialect = PostgresDialect(postgres_dsn)
        try:
            reopened = ArtifactStore(tmp_path / "artifacts", dialect=dialect)

            found = reopened.get_publication(publication.token)
            assert found is not None and found.id == publication_id(publication.token)
            assert [e["value"] for e in reopened.read_events() if e["key"] == "token"] == [
                publication.id
            ]
            conn = reopened._get_connection()
            try:
                stored = [
                    row["token"]
                    for row in conn.execute("SELECT token FROM artifact_publications").fetchall()
                ]
            finally:
                conn.close()
            assert stored == [publication.id]
        finally:
            dialect.close()

    def test_a_read_only_open_leaves_an_older_database_alone(self, postgres_dsn, tmp_path, store):
        """A shared database older nodes still serve: inspecting it must not migrate it."""
        conn = store._get_connection()
        try:
            conn.execute("UPDATE schema_version SET version = 8")
            conn.commit()
        finally:
            conn.close()

        dialect = PostgresDialect(postgres_dsn)
        try:
            with pytest.raises(StoreSchemaMismatch, match="version 8, older"):
                ArtifactStore(tmp_path / "artifacts", dialect=dialect, read_only=True)

            conn = dialect.connect()
            try:
                stamped = conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
                assert stamped["v"] == 8
            finally:
                conn.close()
        finally:
            dialect.close()

    def test_column_exists_reports_truthfully(self, store):
        conn = store._get_connection()
        try:
            assert store._dialect.column_exists(conn, "artifact_versions", "content_sha256")
            assert not store._dialect.column_exists(conn, "artifact_versions", "nope")
        finally:
            conn.close()


class TestOneActivePublicationPerVersion:
    """One revocation withdraws a version, so it has one live link even when publishes race."""

    @staticmethod
    def _ready(store, artifact_id: str) -> int:
        version = store.create_artifact(artifact_id, f"prov-{artifact_id}", _spec())
        with store.open_blob_writer(artifact_id, version) as writer:
            writer.write(b"figure bytes")
        store.finalize_artifact(artifact_id, version, schema_json="", row_count=1, byte_size=12)
        return version

    def test_a_publish_racing_another_returns_the_winners_grant(self, store, monkeypatch):
        version = self._ready(store, "fig")
        real_mint = secrets.token_urlsafe
        rival: list = []
        started: list = []

        def mint_after_a_rival_publishes(nbytes: int) -> str:
            # Between this publish's check for an active grant and its insert, a rival on its
            # own connection publishes the same version and commits.
            if not started:
                started.append(True)
                thread = threading.Thread(
                    target=lambda: rival.append(store.publish_artifact("fig", version))
                )
                thread.start()
                thread.join()
            return real_mint(nbytes)

        monkeypatch.setattr(secrets, "token_urlsafe", mint_after_a_rival_publishes)
        publication = store.publish_artifact("fig", version)
        monkeypatch.undo()

        assert len(rival) == 1
        assert publication.id == rival[0].id and publication.token == ""
        assert [p.id for p in store.list_publications()] == [rival[0].id]
        assert [e["action"] for e in store.read_events()] == ["publish"]

    def test_upgrading_keeps_the_oldest_of_duplicate_active_grants(
        self, postgres_dsn, tmp_path, store
    ):
        version = self._ready(store, "fig")
        oldest = store.publish_artifact("fig", version)
        newer_id = "b" * 64
        conn = store._get_connection()
        try:
            conn.execute("DROP INDEX idx_publications_active")
            conn.execute(
                "INSERT INTO artifact_publications "
                "(token, artifact_id, version, tenant, published_at) VALUES (?, ?, ?, '', ?)",
                (newer_id, "fig", version, oldest.published_at + 1),
            )
            conn.execute("DELETE FROM schema_version WHERE version >= 10")
            conn.commit()
        finally:
            conn.close()

        dialect = PostgresDialect(postgres_dsn)
        try:
            reopened = ArtifactStore(tmp_path / "artifacts", dialect=dialect)

            assert [p.id for p in reopened.list_publications()] == [oldest.id]
            states = {p.id: p.is_active for p in reopened.list_publications(include_revoked=True)}
            assert states == {oldest.id: True, newer_id: False}
            withdrawn = [e for e in reopened.read_events() if e["action"] == "withdraw"]
            assert [(e["artifact_id"], e["to_version"], e["value"]) for e in withdrawn] == [
                ("fig", version, newer_id)
            ]
            conn = reopened._get_connection()
            try:
                with pytest.raises(dialect.integrity_error):
                    conn.execute(
                        "INSERT INTO artifact_publications "
                        "(token, artifact_id, version, tenant, published_at) "
                        "VALUES (?, ?, ?, '', 0)",
                        ("c" * 64, "fig", version),
                    )
                conn.rollback()
            finally:
                conn.close()
        finally:
            dialect.close()


class TestGraph:
    """Gate 2's graph steps on Postgres: the recursive walk and the batch write."""

    def test_put_batch_read_back_and_walk(self, store):
        leaf = NodeSpec(domain="test/table", payload=b"s3://bucket/events")
        first = NodeSpec(domain="test/cell", payload=b"a", edges=(Edge("rows", 0, 0),))
        second = NodeSpec(
            domain="test/cell", payload=b"b", edges=(Edge("left", 0, 0), Edge("right", 0, 1))
        )
        ids = store.graph.put_batch([leaf, first, second])
        assert store.graph.put_batch([leaf, first, second]) == ids
        leaf_id, first_id, second_id = ids

        record = store.graph.get(second_id)
        assert record is not None and record.payload == b"b"
        assert [(p.role, p.target_node_id) for p in store.graph.inputs(second_id)] == [
            ("left", leaf_id),
            ("right", first_id),
        ]
        assert set(store.graph.ancestors([second_id])) == {leaf_id, first_id}
        assert set(store.graph.dependents(leaf_id)) == {first_id, second_id}
        assert store.graph.topological_order([second_id]) == [leaf_id, first_id, second_id]
        # Both are direct inputs, so depth ties and the id decides.
        assert store.graph.ancestors([second_id], traversal=Traversal(max_depth=1)) == sorted(
            [leaf_id, first_id]
        )

    def test_a_version_records_its_definition(self, store):
        version = store.create_artifact(
            "a1", "prov-1", _spec(), definition=[NodeSpec("test/cell", b"x")]
        )
        node = store.definition_of("a1", version)
        assert node is not None
        assert store.graph.get(node) is not None
        store.write_blob("a1", version, b"bytes")
        store.finalize_artifact("a1", version, "{}", row_count=0, byte_size=0)
        assert store.versions_lacking_definition() == []


def _second_store(postgres_dsn, artifact_dir) -> ArtifactStore:
    """Another node on the same database and blob directory."""
    return ArtifactStore(artifact_dir, dialect=PostgresDialect(postgres_dsn))


def _ready(store, artifact_id, provenance, data=b"bytes"):
    version = store.create_artifact(artifact_id, provenance, _spec())
    store.write_blob(artifact_id, version, data)
    return store.finalize_artifact(artifact_id, version, "{}", 1, len(data))


class TestProvenanceRaces:
    """Writers under different ids share a provenance: the advisory lock is per id, so
    only the unique index keeps them apart, and every path has to resolve its rejection."""

    def test_an_import_overtaken_between_its_check_and_its_insert_lands_on_the_winner(
        self, store, postgres_dsn, tmp_path
    ):
        record = ArtifactVersion(
            id="imported",
            version=1,
            state="ready",
            provenance_hash="P",
            schema_json="{}",
            row_count=1,
            byte_size=5,
            created_at=1.0,
            transform_spec=None,
            input_versions=None,
            tenant=None,
            principal=None,
            content_sha256=None,
        )
        original = store._import_no_op
        calls = []

        def competitor():
            other = _second_store(postgres_dsn, tmp_path / "artifacts")
            try:
                _ready(other, "local", "P", b"local")
            finally:
                other.close()

        def racing_no_op(conn, rec):
            result = original(conn, rec)
            calls.append(result)
            if len(calls) == 2:
                # Inside the import's write transaction, after its check.
                t = threading.Thread(target=competitor)
                t.start()
                t.join()
            return result

        store._import_no_op = racing_no_op
        landed = store.import_artifact(record, b"bytes")

        assert (landed.id, landed.version, landed.written) == ("local", 1, False)
        assert store.get_artifact("imported", 1) is None
        assert list((tmp_path / "artifacts" / "blobs").glob("imported~*")) == []
        assert store.read_blob("local", 1) == b"local"

    def test_the_finalize_integrity_branch_returns_the_winner(self, store, postgres_dsn, tmp_path):
        original = store.find_by_provenance
        calls = []

        def competitor():
            other = _second_store(postgres_dsn, tmp_path / "artifacts")
            try:
                _ready(other, "b", "P", b"b-bytes")
            finally:
                other.close()

        def racing_find(prov, tenant=None):
            found = original(prov, tenant=tenant)
            calls.append(found)
            if len(calls) == 1:
                t = threading.Thread(target=competitor)
                t.start()
                t.join()
            return found

        store.find_by_provenance = racing_find
        version = store.create_artifact("a", "P", _spec())
        store.write_blob("a", version, b"a-bytes")

        result = store.finalize_artifact("a", version, "{}", 1, 7)

        assert calls[0] is None and len(calls) == 2
        assert (result.id, result.version) == ("b", 1)
        assert store.get_artifact("a", version).state == "superseded"
        assert store.read_blob("a", version) == b"b-bytes"
        assert not store.blob_store.blob_exists("a", version)

    def test_two_runs_promoting_the_same_provenances_in_opposite_orders_both_finish(
        self, store, postgres_dsn, tmp_path, monkeypatch
    ):
        """Each row is promoted in provenance order whatever the caller's, so the two
        transactions queue on the first provenance instead of deadlocking on each other's
        unique-index entries; the loser's rejection is retried and it wins the second round."""
        other = _second_store(postgres_dsn, tmp_path / "artifacts")
        original = ArtifactStore._promote_staged
        barrier = threading.Barrier(2, timeout=3)

        class PausedAfterFirstPromote:
            """The connection, pausing once the first row of this batch is ready."""

            def __init__(self, conn):
                self._conn = conn
                self._promoted = 0

            def __getattr__(self, name):
                return getattr(self._conn, name)

            def execute(self, sql, params=()):
                cursor = self._conn.execute(sql, params)
                if "SET state = 'ready'" in sql:
                    self._promoted += 1
                    if self._promoted == 1:
                        try:
                            barrier.wait()
                        except threading.BrokenBarrierError:
                            # The other run is queued behind this one's first row.
                            pass
                return cursor

        def paused(conn, staged, now):
            original(PausedAfterFirstPromote(conn), staged, now)

        monkeypatch.setattr(ArtifactStore, "_promote_staged", staticmethod(paused))

        def stage(st, artifact_id, prov):
            v = st.create_artifact(artifact_id, prov, _spec())
            st.write_blob(artifact_id, v, b"x")
            return StagedVersion(artifact_id, v, "{}", 1, 1, "d")

        a = [stage(store, "a1", "p1"), stage(store, "a2", "p2")]
        b = [stage(other, "b2", "p2"), stage(other, "b1", "p1")]
        outcomes: dict[str, object] = {}

        def run(name, st, staged):
            try:
                outcomes[name] = st.finalize_canonical_together(staged)
            except Exception as exc:  # noqa: BLE001
                outcomes[name] = exc

        threads = [
            threading.Thread(target=run, args=("a", store, a)),
            threading.Thread(target=run, args=("b", other, b)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        other.close()

        assert not any(isinstance(v, Exception) for v in outcomes.values()), outcomes
        assert all(v.state == "ready" for name in ("a", "b") for v in outcomes[name])
        # One run's outputs stayed ready; the other's were superseded by the retry.
        ready = {i for i in ("a1", "a2", "b1", "b2") if store.get_artifact(i, 1).state == "ready"}
        assert ready in ({"a1", "a2"}, {"b1", "b2"})


class TestPromotionOnPostgres:
    def test_a_promoted_version_carries_its_requirements(self, store):
        _ready(store, "file-1", "prov-f", b"file")
        manifest = store.create_artifact(
            "manifest", "prov-m", _spec(), requires=[("file-1", 1)], computation_key="comp-1"
        )
        store.write_blob("manifest", manifest, b"m")
        store.finalize_artifact("manifest", manifest, "{}", 1, 1)
        _ready(store, "manifest", "prov-m2", b"m2")

        promoted = store.promote_version("manifest", manifest)

        assert (promoted.version, promoted.computation_key) == (3, "comp-1")
        assert store.requirements_met(promoted)
        assert [v.version for v in store.versions_of_computation("comp-1")] == [1, 3]
        conn = store._get_connection()
        try:
            edges = conn.execute(
                "SELECT from_version FROM retention_edges WHERE from_artifact_id = 'manifest' "
                "AND to_artifact_id = 'file-1' ORDER BY from_version"
            ).fetchall()
        finally:
            conn.close()
        assert [e["from_version"] for e in edges] == [1, 3]


def _idle_ready(store, artifact_id: str, provenance: str) -> int:
    """A ready version last used long ago."""
    version = store.create_artifact(artifact_id, provenance, _spec(), minted=True)
    store.write_blob(artifact_id, version, b"bytes")
    store.finalize_artifact(artifact_id, version, "{}", row_count=0, byte_size=5)
    conn = store._get_connection()
    try:
        conn.execute(
            "UPDATE artifact_versions SET created_at = 0, last_used_at = 0 WHERE id = ?",
            (artifact_id,),
        )
        conn.commit()
    finally:
        conn.close()
    return version


class TestANoteNeverWaits:
    def test_a_lookup_and_a_read_skip_the_note_on_a_row_another_holds(
        self, store, postgres_dsn, caplog
    ):
        """A sweep or a slow writer on the row must not stall a read (audit SL-7)."""
        version = _idle_ready(store, "hot", "prov-hot")
        connect = store._get_connection

        def without_waiting():
            conn = connect()
            conn.execute("SET lock_timeout = '1ms'")
            return conn

        store._get_connection = without_waiting
        with psycopg.connect(postgres_dsn) as holder:
            holder.execute("SELECT 1 FROM artifact_versions WHERE id = 'hot' FOR UPDATE")
            with caplog.at_level(logging.DEBUG, logger="vestigo.store"):
                found = store.find_by_provenance("prov-hot")
                data = store.read_blob("hot", version)

        assert (found.id, data) == ("hot", b"bytes")
        assert "Could not note a use" not in caplog.text, "the note waited for the lock"
        conn = store._get_connection()
        try:
            row = conn.execute(
                "SELECT last_used_at FROM artifact_versions WHERE id = 'hot'"
            ).fetchone()
        finally:
            conn.close()
        assert row["last_used_at"] == 0


class TestAHoldDuringTheClaimsWait:
    def test_a_root_committed_after_the_claims_snapshot_keeps_the_version(
        self, store, postgres_dsn, monkeypatch
    ):
        """The claim read the holds before it waited for the row (audit SR-E)."""
        version = _idle_ready(store, "held", "prov-held")
        held_among = ArtifactStore._held_among

        def root_committed_meanwhile(conn, keys):
            with psycopg.connect(postgres_dsn) as other:
                for artifact_id, held_version in keys:
                    other.execute(
                        "INSERT INTO retention_roots (tenant, kind, holder, artifact_id, "
                        "version, created_at) VALUES ('', 'pin', 'review', %s, %s, 0)",
                        (artifact_id, held_version),
                    )
            return held_among(conn, keys)

        monkeypatch.setattr(ArtifactStore, "_held_among", staticmethod(root_committed_meanwhile))
        result = store.garbage_collect(max_idle_days=0, collect_latest=True)
        monkeypatch.undo()

        assert result["deleted_count"] == 0
        assert store.read_blob("held", version) == b"bytes"
        assert len(store.retention_roots("held", version)) == 1


class TestRootsKeyedByTenantMigration:
    def test_the_migration_rekeys_the_constraint_and_keeps_the_rows(
        self, store, postgres_dsn, tmp_path
    ):
        """(audit SR-D) The SQLite half is in ``test_schema_migrations.py``."""
        version = _idle_ready(store, "shared", "prov-shared")
        store.retain("shared", version, kind="pin", holder="review", tenant="a")
        conn = store._get_connection()
        try:
            conn.execute("ALTER TABLE retention_roots DROP CONSTRAINT retention_roots_pkey")
            conn.execute(
                "ALTER TABLE retention_roots ADD PRIMARY KEY (kind, holder, artifact_id, version)"
            )
            conn.execute("DELETE FROM schema_version")
            conn.execute("INSERT INTO schema_version (version, applied_at) VALUES (16, 0)")
            conn.commit()
        finally:
            conn.close()

        reopened = ArtifactStore(tmp_path / "again", dialect=PostgresDialect(postgres_dsn))
        try:
            conn = reopened._get_connection()
            try:
                key = [
                    row["attname"]
                    for row in conn.execute(
                        "SELECT a.attname FROM pg_index i "
                        "JOIN LATERAL unnest(i.indkey) WITH ORDINALITY AS k(attnum, n) ON true "
                        "JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum "
                        "WHERE i.indrelid = 'retention_roots'::regclass AND i.indisprimary "
                        "ORDER BY k.n"
                    ).fetchall()
                ]
            finally:
                conn.close()
            assert key == ["tenant", "kind", "holder", "artifact_id", "version"]
            assert [r["tenant"] for r in reopened.retention_roots("shared", version)] == ["a"]
            reopened.retain("shared", version, kind="pin", holder="review", tenant="b")
            tenants = sorted(r["tenant"] for r in reopened.retention_roots("shared", version))
            assert tenants == ["a", "b"]
        finally:
            reopened.close()


class TestStagingsKeyedByTokenMigration:
    def test_the_migration_rekeys_the_table_and_keeps_its_stagings(
        self, store, postgres_dsn, tmp_path
    ):
        """The SQLite half is the migration-shape test in ``test_schema_migrations.py``."""
        source = tmp_path / "payload"
        source.write_bytes(b"payload")
        digest = hashlib.sha256(b"payload").hexdigest()
        tenant_key = hashlib.sha256(b"acme").hexdigest()[:16]
        conn = store._get_connection()
        try:
            conn.execute("DROP TABLE import_staging")
            conn.execute(
                "CREATE TABLE import_staging (tenant TEXT NOT NULL DEFAULT '', "
                "content_sha256 TEXT NOT NULL, byte_size BIGINT NOT NULL, "
                "staged_at DOUBLE PRECISION NOT NULL, PRIMARY KEY (tenant, content_sha256))"
            )
            conn.execute(
                "INSERT INTO import_staging VALUES ('acme', ?, 7, ?)", (digest, time.time())
            )
            conn.execute("DELETE FROM schema_version")
            conn.execute("INSERT INTO schema_version (version, applied_at) VALUES (20, 0)")
            conn.commit()
        finally:
            conn.close()

        reopened = ArtifactStore(tmp_path / "again", dialect=PostgresDialect(postgres_dsn))
        try:
            conn = reopened._get_connection()
            try:
                key = [
                    row["attname"]
                    for row in conn.execute(
                        "SELECT a.attname FROM pg_index i "
                        "JOIN LATERAL unnest(i.indkey) WITH ORDINALITY AS k(attnum, n) ON true "
                        "JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum "
                        "WHERE i.indrelid = 'import_staging'::regclass AND i.indisprimary "
                        "ORDER BY k.n"
                    ).fetchall()
                ]
                states = conn.execute("SELECT state FROM import_staging").fetchall()
            finally:
                conn.close()
            assert key == ["tenant", "content_sha256", "blob_token"]
            assert [row["state"] for row in states] == ["ready"]
            # The key every staging of the digest had then, in this store's blobs.
            shared = (f"import-staging-{tenant_key}-{digest}", 0)
            reopened.blob_store.publish_blob_from_path(*shared, source)
            with reopened.open_staged_import("acme", digest) as reader:
                assert reader.read() == b"payload"
            reopened.stage_import_blob("acme", digest, source, 7)  # joins it
            reopened.release_staged_import("acme", digest)
            assert reopened.open_staged_import("acme", digest) is None
            assert not reopened.blob_store.blob_exists(*shared)
        finally:
            reopened.close()


class TestHighWaterMigration:
    def test_the_migration_makes_a_bigint_high_water_and_fills_it(
        self, store, postgres_dsn, tmp_path
    ):
        """The SQLite half is in ``test_artifact_store.py`` and the migration-shape test."""
        store.create_artifact("x", "prov-1")
        top = store.create_artifact("x", "prov-2")
        store.create_artifact("y", "prov-y", requires=[("x", top)])
        assert store.delete_artifact("x", top)
        conn = store._get_connection()
        try:
            conn.execute("DROP TABLE artifact_high_water")
            conn.execute("DELETE FROM schema_version")
            conn.execute("INSERT INTO schema_version (version, applied_at) VALUES (21, 0)")
            conn.commit()
        finally:
            conn.close()

        reopened = ArtifactStore(tmp_path / "again", dialect=PostgresDialect(postgres_dsn))
        try:
            conn = reopened._get_connection()
            try:
                version_type = conn.execute(
                    "SELECT data_type FROM information_schema.columns "
                    "WHERE table_name = 'artifact_high_water' AND column_name = 'version'"
                ).fetchone()["data_type"]
            finally:
                conn.close()
            assert version_type == "bigint"
            assert reopened.create_artifact("x", "prov-3") == top + 1
        finally:
            reopened.close()


class TestTheHoldTablesIndexes:
    """Names, aliases and pending changes indexed by the version they hold, which every
    chunk of a sweep's claim asks, on a new ledger and an old one."""

    INDEXES = frozenset({"idx_names_version", "idx_aliases_version", "idx_pending_version"})

    def _present(self, store) -> set[str]:
        conn = store._get_connection()
        try:
            rows = conn.execute("SELECT indexname FROM pg_indexes").fetchall()
        finally:
            conn.close()
        return {row["indexname"] for row in rows} & self.INDEXES

    def test_a_new_ledger_has_them_and_an_older_one_gets_them(self, store, postgres_dsn, tmp_path):
        assert self._present(store) == self.INDEXES
        conn = store._get_connection()
        try:
            for name in self.INDEXES:
                conn.execute(f"DROP INDEX {name}")
            conn.execute("DELETE FROM schema_version WHERE version >= 19")
            conn.commit()
        finally:
            conn.close()

        reopened = ArtifactStore(tmp_path / "artifacts", dialect=PostgresDialect(postgres_dsn))
        try:
            assert self._present(reopened) == self.INDEXES
        finally:
            reopened.close()


class TestTheOpenBuildIndex:
    """``find_open_build``'s index, on a new ledger and on one whose builds were indexed
    by their computation alone."""

    def _present(self, store) -> set[str]:
        conn = store._get_connection()
        try:
            rows = conn.execute("SELECT indexname FROM pg_indexes").fetchall()
        finally:
            conn.close()
        return {row["indexname"] for row in rows} & {"idx_build_open", "idx_build_computation"}

    def test_a_new_ledger_has_it_and_an_older_one_trades_for_it(
        self, store, postgres_dsn, tmp_path
    ):
        BuildStore(store.db_path, dialect=store.dialect)
        assert self._present(store) == {"idx_build_open"}
        conn = store._get_connection()
        try:
            conn.execute("DROP INDEX idx_build_open")
            conn.execute("CREATE INDEX idx_build_computation ON artifact_builds(computation_key)")
            conn.execute("DELETE FROM schema_version WHERE version >= 20")
            conn.commit()
        finally:
            conn.close()

        reopened = ArtifactStore(tmp_path / "artifacts", dialect=PostgresDialect(postgres_dsn))
        try:
            assert self._present(reopened) == {"idx_build_open"}
        finally:
            reopened.close()


class TestOneClockForEveryHost:
    """Lease decisions read the database's clock, so a host whose own clock runs two
    minutes ahead, past a one-minute lease, still finds the lease live."""

    @staticmethod
    def _live_build(store: ArtifactStore, tmp_path) -> BuildStore:
        builds = BuildStore(tmp_path / "x.sqlite", dialect=store.dialect)
        version = store.create_artifact("art", "prov-art", _spec())
        builds.create_build(build_id="b", artifact_id="art", version=version, executor_ref="x")
        assert builds.open_attempt(
            "b",
            "a1",
            writable_until=builds.now() + 3600,
            lease_owner="runner-1",
            lease_duration_seconds=60.0,
        )
        return builds

    @staticmethod
    def _run_ahead(monkeypatch: pytest.MonkeyPatch) -> None:
        real = time.time
        monkeypatch.setattr(time, "time", lambda: real() + 120)

    def test_a_host_running_ahead_finds_a_live_lease_live(self, store, tmp_path, monkeypatch):
        builds = self._live_build(store, tmp_path)
        self._run_ahead(monkeypatch)

        assert builds.list_expired_leases(dispatch=None) == []
        assert not builds.reclaim_expired_build("b", "runner-2", dispatch=None)
        assert builds.renew_lease("b", "runner-1", 60.0, attempt="a1")
        assert ReleaseStore(store, builds).prepare("b", "a1", "checkpoint").state == "preparing"

    def test_a_zombie_sweep_on_a_host_running_ahead_spares_a_live_build(
        self, store, tmp_path, monkeypatch
    ):
        self._live_build(store, tmp_path)
        self._run_ahead(monkeypatch)

        assert store.sweep_zombie_builds(max_age_seconds=60) == 0
        assert store.get_artifact("art", 1).state == "building"


class TestEqualBytesOnPostgres:
    """A version coming to read another's bytes, against a sweep's batch."""

    def test_outputs_finalized_together_wait_for_a_batch_claiming_what_they_read(
        self, store, postgres_dsn
    ):
        """The batch claims a ready row the promote supersedes, then the row whose bytes
        the promote reads: had the promote locked that one first, the two would deadlock
        (review finding 1)."""
        data = b"shared-bytes"
        for artifact_id, provenance, held in (("h", "ph", data), ("r", "ps", b"other")):
            version = store.create_artifact(artifact_id, provenance, _spec())
            store.write_blob(artifact_id, version, held)
            store.finalize_artifact(artifact_id, version, "{}", row_count=0, byte_size=len(held))
        staged_version = store.create_artifact("s", "ps", _spec())
        store.write_blob("s", staged_version, data)
        staged = StagedVersion(
            "s", staged_version, "{}", 0, len(data), hashlib.sha256(data).hexdigest()
        )
        errors: list[BaseException] = []

        def write() -> None:
            try:
                store.finalize_canonical_together([staged])
            except BaseException as exc:
                errors.append(exc)

        node = PostgresDialect(postgres_dsn)
        batch = node.connect()
        try:
            node.begin_write(batch, _SWEEP_KEY)
            batch.execute("UPDATE artifact_versions SET state = state WHERE id = 'r'")
            writing = threading.Thread(target=write)
            writing.start()
            until_it_waits(store, writing)
            batch.execute("UPDATE artifact_versions SET state = state WHERE id = 'h'")
        finally:
            batch.rollback()
            batch.close()
            node.close()
        writing.join()

        assert errors == []
        assert store.read_blob("s", staged_version) == data
        assert store.get_artifact("r", 1).state == "superseded"

    @staticmethod
    def _blob_of(store, artifact_id: str) -> str | None:
        conn = store._get_connection()
        try:
            row = conn.execute(
                "SELECT blob_of FROM artifact_versions WHERE id = ? AND version = 1", (artifact_id,)
            ).fetchone()
        finally:
            conn.close()
        return row["blob_of"]

    def test_a_holder_another_writer_has_locked_is_passed_over(self, store, postgres_dsn):
        """Sharing never puts a writer in a wait it would not be in without it: the
        version keeps its own bytes instead (third review, finding 2)."""
        data = b"shared-bytes"
        _ready(store, "h", "ph", data)
        node = PostgresDialect(postgres_dsn)
        writer = node.connect()
        try:
            writer.execute(
                "UPDATE artifact_versions SET last_used_at = last_used_at WHERE id = 'h'"
            )
            finalizing = threading.Thread(target=_ready, args=(store, "r", "pr", data))
            finalizing.start()
            until_it_waits(store, finalizing)
            waited = finalizing.is_alive()
        finally:
            writer.rollback()
            writer.close()
            node.close()
        finalizing.join()

        assert not waited, "the finalize waited for the holder another writer locked"
        assert self._blob_of(store, "r") is None
        assert store.read_blob("r", 1) == data

    def test_two_versions_reading_one_holder_at_once_both_read_it(
        self, store, postgres_dsn, tmp_path, monkeypatch
    ):
        """Readers share the holder's lock, so neither passes it over."""
        data = b"shared-bytes"
        _ready(store, "h", "ph", data)
        other = _second_store(postgres_dsn, store.artifact_dir)
        lock = ArtifactStore._lock_sharing

        def another_meanwhile(self, conn, holder, key):
            locked = lock(self, conn, holder, key)
            if self is store:
                _ready(other, "r2", "pr2", data)
            return locked

        monkeypatch.setattr(ArtifactStore, "_lock_sharing", another_meanwhile)
        try:
            _ready(store, "r1", "pr1", data)
        finally:
            monkeypatch.undo()
            other.close()

        assert self._blob_of(store, "r1") == self._blob_of(store, "r2") == "h@v=1"

    def _building(self, store, artifact_id: str, provenance: str, data: bytes) -> int:
        version = store.create_artifact(artifact_id, provenance, _spec())
        store.write_blob(artifact_id, version, data)
        return version

    def _staged(self, store, artifact_id: str, provenance: str, data: bytes) -> StagedVersion:
        version = self._building(store, artifact_id, provenance, data)
        digest = hashlib.sha256(data).hexdigest()
        return StagedVersion(artifact_id, version, "{}", 0, len(data), digest)

    def test_two_reruns_of_one_id_share_the_row_they_supersede(self, store, monkeypatch):
        """Each supersedes x@1, then shares it: the first's share is granted at once on
        the row it holds, and the second waits for the first at the supersede, not
        behind a share it holds itself (finding 1)."""
        data = b"shared-bytes"
        _ready(store, "x", "px", data)
        v2, v3 = (self._building(store, "x", "px", data) for _ in range(2))

        errors = first_paused(
            store,
            monkeypatch,
            lambda: store.finalize_artifact("x", v2, "{}", 0, len(data)),
            lambda: store.finalize_artifact("x", v3, "{}", 0, len(data)),
            after="_lock_sharing",
        )

        assert errors == {}
        assert store.find_by_provenance("px").version == v3
        conn = store._get_connection()
        try:
            rows = conn.execute(
                "SELECT version, blob_of FROM artifact_versions WHERE id = 'x' ORDER BY version"
            ).fetchall()
        finally:
            conn.close()
        assert [(row["version"], row["blob_of"]) for row in rows] == [
            (1, None),
            (v2, "x@v=1"),
            (v3, "x@v=1"),
        ]
        assert store.read_blob("x", v3) == data

    def test_a_rerun_and_another_id_promoted_on_its_provenance_never_deadlock(
        self, store, monkeypatch
    ):
        """Finding 1, a finalize against finalize_canonical_together."""
        data = b"shared-bytes"
        _ready(store, "x", "p", data)
        v2 = self._building(store, "x", "p", data)
        staged = self._staged(store, "y", "p", data)

        errors = first_paused(
            store,
            monkeypatch,
            lambda: store.finalize_artifact("x", v2, "{}", 0, len(data)),
            lambda: store.finalize_canonical_together([staged]),
            after="_lock_sharing",
        )

        assert errors == {}
        assert store.find_by_provenance("p").id == "y"
        assert store.read_blob("x", v2) == data

    def test_two_promotions_of_one_provenance_never_deadlock(self, store, monkeypatch):
        """Finding 1, finalize_canonical_together against itself."""
        data = b"shared-bytes"
        _ready(store, "x", "p", data)
        y, z = (self._staged(store, artifact_id, "p", data) for artifact_id in "yz")

        errors = first_paused(
            store,
            monkeypatch,
            lambda: store.finalize_canonical_together([y]),
            lambda: store.finalize_canonical_together([z]),
            after="_lock_sharing",
        )

        assert errors == {}
        assert store.find_by_provenance("p").id == "z"

    def test_a_promotion_and_a_finalize_of_one_row_never_deadlock(self, store, monkeypatch):
        """Both lock the row they make ready before the row they supersede (finding 3)."""
        _ready(store, "x", "p", b"old bytes")
        data = b"new bytes!"
        staged = self._staged(store, "x", "p", data)

        errors = first_paused(
            store,
            monkeypatch,
            lambda: store.finalize_canonical_together([staged]),
            lambda: store.finalize_artifact("x", staged.version, "{}", 0, len(data)),
            # In the transaction, as it shares: not the look before it that hashes.
            before=lambda sql, params: "SELECT tenant, blob_attempt" in sql,
        )

        assert errors == {}
        assert store.find_by_provenance("p").version == staged.version
        assert store.read_blob("x", staged.version) == data

    def test_a_finalize_shares_only_after_waiting_on_a_promotion_s_index_entry(
        self, store, monkeypatch
    ):
        """The promotion makes a@1 ready under P, then supersedes h@1 (Q); the finalize of
        z@1 (P, h's bytes) waits on a@1's uncommitted unique-index entry. Had it shared h@1
        before that wait, the supersede would wait on its share (fifth review, cycle A)."""
        data = b"shared-bytes"
        _ready(store, "h", "Q", data)
        staged = [self._staged(store, "a", "P", b"a bytes"), self._staged(store, "c", "Q", b"c")]
        z = self._building(store, "z", "P", data)

        errors = first_paused(
            store,
            monkeypatch,
            lambda: store.finalize_canonical_together(staged),
            lambda: store.finalize_artifact("z", z, "{}", 0, len(data)),
            before=lambda sql, params: "SET state = 'superseded'" in sql and "Q" in params,
        )

        assert errors == {}
        assert store.find_by_provenance("P").id == "a"
        assert store.get_artifact("z", z).state == "superseded"


@pytest.fixture
def guarded(store):
    """The store with every ledger table made, then guarded."""
    builds = BuildStore(store.db_path, dialect=store.dialect)
    try:
        ReleaseStore(store, builds)
        store.graph.put_batch([NodeSpec("test/node", b"payload")])
        store.install_guards()
        yield store
    finally:
        builds.close()


def _direct(dsn: str, sql: str, params: tuple = ()) -> None:
    """Run *sql* as someone with the database and no store would."""
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(sql, params)


class TestGuardsRefuseRewritingTheTrail:
    @pytest.mark.parametrize(
        "assignment",
        [
            "provenance_hash = 'forged'",
            "transform_spec = '{}'",
            "principal = 'mallory'",
            "tenant = 'other'",
            "id = 'renamed'",
            "version = 99",
            "content_sha256 = repeat('0', 64)",
            "content_sha256 = NULL",
            'input_versions = \'{"x": "2"}\'',
            "state = 'building'",
            "state = 'failed'",
            "schema_json = '{\"x\": 1}'",
            "row_count = 99",
            "byte_size = 99",
            "created_at = 0",
            "minted = 1",
            "release_id = 'r'",
            "computation_key = 'k'",
        ],
    )
    def test_a_finished_version_keeps_what_it_recorded(self, guarded, postgres_dsn, assignment):
        version = _ready(guarded, "v", "prov-v").version
        _direct(postgres_dsn, 'UPDATE artifact_versions SET input_versions = \'{"x": "1"}\'')

        with pytest.raises(psycopg.errors.TriggeredActionException, match="v@v=1 is ready"):
            _direct(postgres_dsn, f"UPDATE artifact_versions SET {assignment}")
        assert guarded.get_artifact("v", version).provenance_hash == "prov-v"

    @pytest.mark.parametrize(
        "assignment",
        [
            "blob_of = 'other@v=1'",
            "superseded_by = 'other@v=1'",
            "blob_attempt = repeat('c', 32)",
        ],
    )
    def test_a_finished_version_keeps_the_bytes_it_reads(self, guarded, postgres_dsn, assignment):
        _ready(guarded, "v", "prov-v")

        with pytest.raises(psycopg.errors.TriggeredActionException, match="bytes it reads"):
            _direct(postgres_dsn, f"UPDATE artifact_versions SET {assignment}")

    def test_a_recorded_definition_stays_and_an_empty_one_may_be_filled(
        self, guarded, postgres_dsn
    ):
        _ready(guarded, "v", "prov-v")

        _direct(postgres_dsn, "UPDATE artifact_versions SET definition_id = 'node-1'")
        with pytest.raises(psycopg.errors.TriggeredActionException):
            _direct(postgres_dsn, "UPDATE artifact_versions SET definition_id = 'node-2'")

    def test_a_pointer_does_not_become_current_or_lose_its_bytes(self, guarded, postgres_dsn):
        _ready(guarded, "a", "prov-same")
        _ready(guarded, "b", "prov-same")
        where = "WHERE id = 'b'"

        with pytest.raises(psycopg.errors.TriggeredActionException):
            _direct(postgres_dsn, f"UPDATE artifact_versions SET state = 'ready' {where}")
        # Cleared with no copy, it would read a key nobody wrote for it.
        with pytest.raises(psycopg.errors.TriggeredActionException):
            _direct(postgres_dsn, f"UPDATE artifact_versions SET superseded_by = NULL {where}")

    def test_an_empty_digest_is_not_filled_with_anothers_bytes(self, guarded, postgres_dsn):
        _ready(guarded, "x", "prov-x", data=b"theirs")
        _ready(guarded, "v", "prov-v", data=b"mine!!")
        holder = guarded.get_artifact("x", 1)
        with psycopg.connect(postgres_dsn, autocommit=True) as conn:
            # An older row: no digest yet (made so with triggers off for this session).
            conn.execute("SET session_replication_role = replica")
            conn.execute("UPDATE artifact_versions SET content_sha256 = NULL WHERE id = 'v'")
        with pytest.raises(psycopg.errors.TriggeredActionException, match="bytes it reads"):
            _direct(
                postgres_dsn,
                "UPDATE artifact_versions SET content_sha256 = %s, byte_size = %s, "
                "blob_of = 'x@v=1' WHERE id = 'v'",
                (holder.content_sha256, holder.byte_size),
            )

    def test_a_superseded_version_keeps_it_too(self, guarded, postgres_dsn):
        _ready(guarded, "v", "prov-v")
        _ready(guarded, "v", "prov-v")
        assert guarded.get_artifact("v", 1).state == "superseded"

        with pytest.raises(psycopg.errors.TriggeredActionException, match="is superseded"):
            _direct(postgres_dsn, "UPDATE artifact_versions SET principal = 'x' WHERE version = 1")

    def test_what_is_empty_may_be_filled_and_bookkeeping_may_move(self, guarded, postgres_dsn):
        version = _ready(guarded, "v", "prov-v").version
        digest = guarded.get_artifact("v", version).content_sha256

        # Neither a finished row's lineage nor its digest is rewritten by these.
        _direct(postgres_dsn, 'UPDATE artifact_versions SET input_versions = \'{"x": "1"}\'')
        _direct(postgres_dsn, "UPDATE artifact_versions SET last_used_at = 0, state = 'superseded'")
        _direct(postgres_dsn, "UPDATE artifact_versions SET state = 'ready'")
        row = guarded.get_artifact("v", version)
        assert (row.content_sha256, row.input_versions) == (digest, '{"x": "1"}')

    def test_a_building_version_is_not_finished(self, guarded, postgres_dsn):
        version = guarded.create_artifact("b", "prov-b", _spec())

        _direct(
            postgres_dsn, "UPDATE artifact_versions SET provenance_hash = 'p2', principal = 'x'"
        )
        assert guarded.get_artifact("b", version).provenance_hash == "p2"

    def test_a_held_version_is_not_deleted(self, guarded, postgres_dsn):
        version = _ready(guarded, "v", "prov-v").version
        guarded.retain("v", version, kind="pin", holder="audit 2026")

        with pytest.raises(psycopg.errors.TriggeredActionException, match="held by a retention"):
            _direct(postgres_dsn, "DELETE FROM artifact_versions")
        assert guarded.release("v", version, kind="pin", holder="audit 2026")
        _direct(postgres_dsn, "DELETE FROM artifact_versions")
        assert guarded.get_artifact("v", version) is None

    def test_the_guard_finds_the_roots_from_a_session_searching_elsewhere(
        self, guarded, postgres_dsn
    ):
        version = _ready(guarded, "v", "prov-v").version
        guarded.retain("v", version, kind="pin", holder="audit")

        with psycopg.connect(postgres_dsn, autocommit=True) as conn:
            conn.execute("SET search_path TO pg_catalog")
            with pytest.raises(psycopg.errors.TriggeredActionException, match="held by"):
                conn.execute("DELETE FROM public.artifact_versions")

    def test_a_table_of_the_sessions_own_does_not_stand_in_for_the_roots(
        self, guarded, postgres_dsn
    ):
        version = _ready(guarded, "v", "prov-v").version
        guarded.retain("v", version, kind="pin", holder="audit")

        with psycopg.connect(postgres_dsn, autocommit=True) as conn:
            # Searched first by an unqualified name, unless the function says otherwise.
            conn.execute("CREATE TEMP TABLE retention_roots (artifact_id TEXT, version INT)")
            with pytest.raises(psycopg.errors.TriggeredActionException, match="held by"):
                conn.execute("DELETE FROM public.artifact_versions")

    def test_no_ledger_table_is_emptied_in_one_go(self, guarded, postgres_dsn):
        every = [name for name, _ in LEDGER_TABLES] + list(TRANSIENT_TABLES)

        # Installing again changes nothing and guards the same tables.
        assert sorted(guarded.install_guards()) == sorted(every)
        for table in every:
            with pytest.raises(psycopg.errors.TriggeredActionException, match=table):
                _direct(postgres_dsn, f"TRUNCATE {table} CASCADE")


class TestInstallingGuards:
    def test_a_trigger_a_migration_dropped_is_made_again(self, guarded, postgres_dsn):
        _direct(postgres_dsn, "DROP TRIGGER vestigo_guard_truncate ON retention_roots")
        _direct(postgres_dsn, "TRUNCATE retention_roots")

        guarded.install_guards()
        with pytest.raises(psycopg.errors.TriggeredActionException):
            _direct(postgres_dsn, "TRUNCATE retention_roots")

    def test_installing_again_waits_for_no_writer(self, guarded, postgres_dsn):
        _ready(guarded, "v", "prov-v")
        with psycopg.connect(postgres_dsn) as writer:
            writer.execute("UPDATE artifact_versions SET last_used_at = 1")
            # A trigger made or dropped would wait for this transaction's table lock, then
            # give up at the store's lock timeout.
            assert "artifact_versions" in guarded.install_guards()
            writer.rollback()

    def test_an_empty_digest_may_be_filled(self, store, postgres_dsn):
        version = _ready(store, "v", "prov-v").version
        _direct(postgres_dsn, "UPDATE artifact_versions SET content_sha256 = ''")
        store.install_guards()

        _direct(postgres_dsn, "UPDATE artifact_versions SET content_sha256 = repeat('a', 64)")
        assert store.get_artifact("v", version).content_sha256 == "a" * 64


class TestGuardsLetTheStoreWork:
    """Every write the store makes to a version passes the guards."""

    def test_equal_bytes_are_shared(self, guarded):
        first = _ready(guarded, "first", "prov-first")
        second = _ready(guarded, "second", "prov-second")

        assert guarded._blob_key("second", second.version) == ("first", first.version)

    def test_finalize_supersede_refresh_and_promote(self, guarded):
        first = _ready(guarded, "v", "prov-v")
        again = _ready(guarded, "v", "prov-v")
        promoted = guarded.promote_version("v", first.version)
        # A duplicate under another id reads the canonical's bytes through a pointer.
        dup = guarded.create_artifact("w", "prov-v", _spec())
        guarded.write_blob("w", dup, b"bytes")
        guarded.finalize_artifact("w", dup, "{}", 1, 5)

        assert again.state == "ready" and promoted is not None
        assert guarded.get_artifact("v", first.version).state == "superseded"
        assert guarded.get_artifact("w", dup).state == "superseded"
        assert guarded.read_blob("w", dup) == b"bytes"

    def test_a_digest_and_lineage_are_filled_in_where_empty(self, store, postgres_dsn):
        version = _ready(store, "v", "prov-v").version
        _direct(postgres_dsn, "UPDATE artifact_versions SET content_sha256 = NULL")
        store.install_guards()
        record = replace(
            store.get_artifact("v", version), input_versions='{"vestigo://artifact/u@v=1": "1"}'
        )

        assert store.content_digest("v", version) == hashlib.sha256(b"bytes").hexdigest()
        store.import_artifact(record, b"bytes")
        assert store.get_artifact("v", version).input_versions == record.input_versions

    def test_delete_a_canonical_its_pointer_reads(self, guarded):
        canonical = _ready(guarded, "a", "prov-v")
        pointer = guarded.create_artifact("b", "prov-v", _spec())
        guarded.write_blob("b", pointer, b"bytes")
        guarded.finalize_artifact("b", pointer, "{}", 1, 5)

        assert guarded.delete_artifact("a", canonical.version)
        assert guarded.read_blob("b", pointer) == b"bytes"

    def test_sweeps_fail_and_clean_up(self, guarded):
        for n in range(3):
            _ready(guarded, f"old-{n}", f"prov-{n}")
        held = _ready(guarded, "held", "prov-held")
        guarded.retain("held", held.version, kind="pin", holder="kept")
        stale = guarded.create_artifact("stale", "prov-stale", _spec())
        guarded.fail_artifact("stale", guarded.create_artifact("stale", "prov-s2", _spec()))

        result = guarded.garbage_collect(max_idle_days=0, collect_latest=True)
        assert guarded.sweep_zombie_builds(max_age_seconds=0) >= 1
        assert guarded.cleanup_failed(max_age_seconds=0) == 2

        assert result["deleted_count"] >= 3
        assert all(guarded.get_artifact(f"old-{n}", 1) is None for n in range(3))
        assert guarded.get_artifact("held", held.version) is not None
        assert guarded.get_artifact("stale", stale) is None

    def test_a_release_is_accepted(self, guarded):
        builds = BuildStore(guarded.db_path, dialect=guarded.dialect)
        releases = ReleaseStore(guarded, builds)
        target = guarded.create_artifact("target", "prov-run", _spec())
        builds.create_build("b1", "target", target, executor_ref="x@v1", computation_key="k")
        assert builds.open_attempt(
            "b1", "a1", writable_until=time.time() + 3600, lease_owner="runner-1"
        )
        release = releases.prepare("b1", "a1", "final")
        out = guarded.create_artifact("out", "prov-out", _spec(), release_id=release.release_id)
        guarded.write_blob("out", out, b"w")
        staged = StagedVersion("out", out, "{}", None, 1, hashlib.sha256(b"w").hexdigest())

        releases.accept(release.release_id, [staged], [])

        assert guarded.get_artifact("out", out).state == "ready"
        builds.close()


class TestGuardsAreForPostgres:
    def test_sqlite_has_none(self, tmp_path):
        store = ArtifactStore(tmp_path / "artifacts")
        try:
            with pytest.raises(ValueError, match="Postgres"):
                store.install_guards()
        finally:
            store.close()
