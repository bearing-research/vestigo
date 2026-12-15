"""Tests for the artifact store: lifecycle, provenance dedup, names, blob I/O, cleanup."""

import hashlib
import json
import math
import os
import sqlite3
import stat
import sys
import threading
import time
from contextlib import closing
from dataclasses import fields, replace

import pyarrow as pa
import pyarrow.ipc as ipc
import pytest

import vestigo.store as store_module
from vestigo import uris
from vestigo.blob_store import BLOB_STREAM_CHUNK_BYTES, S3BlobStore
from vestigo.build_store import BuildStore
from vestigo.graph import NodeSpec
from vestigo.provenance import (
    TransformSpec,
    checkpoint_output_key,
    compute_provenance_hash,
    parse_transform_spec,
)
from vestigo.releases import ReleaseStore
from vestigo.sql_backend import SqlDialect, SqliteDialect, create_tables
from vestigo.store import (
    _VERSION_FIELDS,
    ALL_TENANTS,
    IMPORT_STAGING_TTL_SECONDS,
    ArtifactIdTaken,
    ArtifactImportConflict,
    ArtifactImportInProgress,
    ArtifactNotFoundError,
    ArtifactStore,
    ArtifactVersion,
    BlobNotVerified,
    ImportStagingLost,
    NameStatus,
    StagedVersion,
    _ancestor_of,
    _deletion_order,
    _Holds,
    attempt_blob_id,
    get_artifact_store,
    publication_id,
    publication_key,
    reject_unsafe_artifact_id,
    reset_artifact_store,
)


@pytest.fixture
def artifact_dir(tmp_path):
    """Create a temporary artifact directory."""
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    yield artifact_dir
    reset_artifact_store()


@pytest.fixture
def store(artifact_dir):
    """An artifact store."""
    store = ArtifactStore(artifact_dir)
    yield store
    store.close()


class TestTransformSpec:
    def test_canonical_json(self):
        spec = TransformSpec(
            executor="local://duckdb_sql@v1",
            params={"sql": "SELECT * FROM input"},
            inputs=["vestigo://table/db.events"],
        )
        json_str = spec.canonical_json
        data = json.loads(json_str)
        assert data["executor"] == "local://duckdb_sql@v1"
        assert data["params"] == {"sql": "SELECT * FROM input"}
        assert data["inputs"] == ["vestigo://table/db.events"]

    def test_parse(self):
        json_str = json.dumps(
            {
                "executor": "local://duckdb_sql@v1",
                "params": {"sql": "SELECT 1"},
                "inputs": [],
            }
        )
        spec = parse_transform_spec(json_str)
        assert spec == TransformSpec("local://duckdb_sql@v1", {"sql": "SELECT 1"}, [])

    def test_roundtrip(self):
        original = TransformSpec(
            executor="local://polars_expr@v1",
            params={"expr": "col('a') + 1"},
            inputs=["input1", "input2"],
        )
        assert parse_transform_spec(original.canonical_json) == original

    @pytest.mark.parametrize("text", [None, "", "{not json", "[1, 2]", "null"])
    def test_an_absent_or_unreadable_spec_parses_to_none(self, text):
        """Rows arrive from other servers too, so an unreadable spec reads as unrecorded."""
        assert parse_transform_spec(text) is None

    def test_missing_or_mistyped_fields_read_as_empty(self):
        spec = parse_transform_spec(json.dumps({"params": "oops", "inputs": {"a": 1}}))
        assert spec == TransformSpec(executor="", params={}, inputs=[])

    def test_an_artifact_version_reads_its_spec_and_params(self):
        stored = TransformSpec("notebook/cell@v1", {"content_type": "json/object"}, ["u"])
        version = ArtifactVersion(
            id="a",
            version=1,
            state="ready",
            provenance_hash="p",
            transform_spec=stored.canonical_json,
        )
        assert version.spec == stored
        assert version.params == {"content_type": "json/object"}

    @pytest.mark.parametrize("transform_spec", [None, "{not json"])
    def test_an_artifact_version_without_a_readable_spec_has_empty_params(self, transform_spec):
        version = ArtifactVersion(
            id="a", version=1, state="ready", provenance_hash="p", transform_spec=transform_spec
        )
        assert version.spec is None
        assert version.params == {}


class TestVersionRowMapping:
    def test_the_select_list_is_the_dataclass(self):
        # Every SELECT of a version and its constructor read `_VERSION_FIELDS`; a
        # column added to the dataclass alone would come back as its default.

        assert _VERSION_FIELDS == tuple(field.name for field in fields(ArtifactVersion))


class TestProvenanceHash:
    def test_deterministic(self):
        spec = TransformSpec(
            executor="local://duckdb_sql@v1",
            params={"sql": "SELECT 1"},
            inputs=[],
        )
        hash1 = compute_provenance_hash(["abc", "def"], spec)
        hash2 = compute_provenance_hash(["abc", "def"], spec)
        assert hash1 == hash2

    def test_input_order_independent(self):
        spec = TransformSpec(
            executor="local://duckdb_sql@v1",
            params={"sql": "SELECT 1"},
            inputs=[],
        )
        hash1 = compute_provenance_hash(["abc", "def"], spec)
        hash2 = compute_provenance_hash(["def", "abc"], spec)
        assert hash1 == hash2

    def test_different_inputs_different_hash(self):
        spec = TransformSpec(
            executor="local://duckdb_sql@v1",
            params={"sql": "SELECT 1"},
            inputs=[],
        )
        hash1 = compute_provenance_hash(["abc"], spec)
        hash2 = compute_provenance_hash(["xyz"], spec)
        assert hash1 != hash2

    def test_different_transform_different_hash(self):
        spec1 = TransformSpec(
            executor="local://duckdb_sql@v1",
            params={"sql": "SELECT 1"},
            inputs=[],
        )
        spec2 = TransformSpec(
            executor="local://duckdb_sql@v1",
            params={"sql": "SELECT 2"},
            inputs=[],
        )
        hash1 = compute_provenance_hash(["abc"], spec1)
        hash2 = compute_provenance_hash(["abc"], spec2)
        assert hash1 != hash2

    def test_spec_bytes_and_hash_are_pinned(self):
        """Every stored provenance hash depends on these bytes: a format change orphans them all."""
        spec = TransformSpec(
            executor="local://duckdb_sql@v1",
            params={"sql": "SELECT * FROM input0", "b": [1, 2], "a": {"z": 1, "y": None}},
            # Inputs are opaque bytes to the hash: the scheme is whatever the consumer wrote.
            inputs=["strata://artifact/b@v=2", "file:///wh#db.events"],
        )
        assert spec.canonical_json == (
            '{"executor": "local://duckdb_sql@v1", '
            '"inputs": ["strata://artifact/b@v=2", "file:///wh#db.events"], '
            '"params": {"a": {"y": null, "z": 1}, "b": [1, 2], "sql": "SELECT * FROM input0"}}'
        )
        assert (
            compute_provenance_hash(["h2", "h1"], spec)
            == "c96cecb9766d0728d2fc1ac223f0026613001bfbbd6b475b80933c5bc62eb6ff"
        )


class TestArtifactCRUD:
    def test_create_artifact(self, store):
        """A created artifact starts in building state."""
        version = store.create_artifact(
            artifact_id="test-id",
            provenance_hash="hash123",
        )
        assert version == 1

        artifact = store.get_artifact("test-id", version)
        assert artifact is not None
        assert artifact.id == "test-id"
        assert artifact.version == 1
        assert artifact.state == "building"
        assert artifact.provenance_hash == "hash123"

    def test_create_increments_version(self, store):
        v1 = store.create_artifact("test-id", "hash1")
        v2 = store.create_artifact("test-id", "hash2")
        v3 = store.create_artifact("test-id", "hash3")

        assert v1 == 1
        assert v2 == 2
        assert v3 == 3

    @pytest.mark.parametrize(
        ("artifact_id", "refusal"),
        [
            ("a/b", "cannot name a path"),
            ("a\\b", "cannot name a path"),
            ("..", "cannot name a path"),
            # "x"'s build attempt writes its bytes under this id.
            ("x~" + "0" * 32, "an attempt id"),
            ("x@v=1", "'@v='"),
            ("", "is required"),
        ],
    )
    def test_an_id_no_blob_key_can_hold_is_refused_before_a_row(self, store, artifact_id, refusal):
        with pytest.raises(ValueError, match=refusal):
            store.create_artifact(artifact_id, "hash1")
        assert store.list_artifacts() == []

    def test_an_id_with_a_tilde_short_of_an_attempt_is_an_id(self, store):
        for artifact_id in ("x~" + "0" * 15, "x~" + "A" * 32, "x~" + "0" * 32 + "y"):
            assert store.create_artifact(artifact_id, f"hash-{artifact_id}") == 1

    def test_create_with_transform_spec(self, store):
        spec = TransformSpec(
            executor="local://duckdb_sql@v1",
            params={"sql": "SELECT 1"},
            inputs=[],
        )
        version = store.create_artifact(
            artifact_id="test-id",
            provenance_hash="hash123",
            transform_spec=spec,
        )
        artifact = store.get_artifact("test-id", version)
        assert artifact.transform_spec == spec.canonical_json

    def test_finalize_artifact(self, store):
        version = store.create_artifact("test-id", "hash123")
        store.write_blob("test-id", version, b"bytes")
        store.finalize_artifact(
            artifact_id="test-id",
            version=version,
            schema_json='{"fields": []}',
            row_count=100,
            byte_size=1024,
        )

        artifact = store.get_artifact("test-id", version)
        assert artifact.state == "ready"
        assert artifact.schema_json == '{"fields": []}'
        assert artifact.row_count == 100
        assert artifact.byte_size == 1024

    def test_finalize_nonexistent_raises(self, store):
        with pytest.raises(ValueError) as exc_info:
            store.finalize_artifact("nonexistent", 1, "{}", 0, 0)
        assert "not found" in str(exc_info.value)

    def test_finalize_already_ready_is_idempotent(self, store):
        """Finalizing an already-ready artifact returns the existing one."""
        version = store.create_artifact("test-id", "hash123")
        store.write_blob("test-id", version, b"bytes")
        first_result = store.finalize_artifact("test-id", version, "{}", 0, 0)

        # Finalize is idempotent.
        second_result = store.finalize_artifact("test-id", version, "{}", 0, 0)
        assert second_result is not None
        assert second_result.id == first_result.id
        assert second_result.version == first_result.version
        assert second_result.state == "ready"

    def test_fail_artifact(self, store):
        version = store.create_artifact("test-id", "hash123")
        store.fail_artifact("test-id", version)

        artifact = store.get_artifact("test-id", version)
        assert artifact.state == "failed"

    def test_get_nonexistent(self, store):
        result = store.get_artifact("nonexistent", 1)
        assert result is None

    def test_get_latest_version(self, store):
        """Returns the latest ready version."""
        v1 = store.create_artifact("test-id", "hash1")
        store.write_blob("test-id", v1, b"bytes")
        store.finalize_artifact("test-id", v1, "{}", 100, 1000)

        v2 = store.create_artifact("test-id", "hash2")
        store.write_blob("test-id", v2, b"bytes")
        store.finalize_artifact("test-id", v2, "{}", 200, 2000)

        # v3 is still building.
        store.create_artifact("test-id", "hash3")

        # Latest is v2, the highest ready version.
        latest = store.get_latest_version("test-id")
        assert latest is not None
        assert latest.version == 2
        assert latest.row_count == 200


class TestProvenanceLookup:
    def test_find_by_provenance(self, store):
        version = store.create_artifact("test-id", "unique-hash")
        store.write_blob("test-id", version, b"bytes")
        store.finalize_artifact("test-id", version, "{}", 100, 1000)

        found = store.find_by_provenance("unique-hash")
        assert found is not None
        assert found.id == "test-id"
        assert found.version == version

    def test_find_by_provenance_not_found(self, store):
        found = store.find_by_provenance("unknown-hash")
        assert found is None

    def test_find_by_provenance_ignores_building(self, store):
        store.create_artifact("test-id", "hash123")
        # Not finalized, so not found.
        found = store.find_by_provenance("hash123")
        assert found is None

    def test_find_by_provenance_ignores_failed(self, store):
        version = store.create_artifact("test-id", "hash123")
        store.fail_artifact("test-id", version)

        found = store.find_by_provenance("hash123")
        assert found is None

    def test_a_lookup_does_not_wait_for_a_writer_to_note_its_use(self, store):
        """The use note is advisory: a hit returns while a sweep holds the write lock,
        rather than waiting the busy timeout behind it. The lock is held throughout,
        so the lookup can only come back by giving the note up."""
        version = store.create_artifact("test-id", "unique-hash")
        store.write_blob("test-id", version, b"bytes")
        store.finalize_artifact("test-id", version, "{}", 100, 1000)
        conn = store._get_connection()
        try:
            conn.execute("UPDATE artifact_versions SET last_used_at = 0")
            conn.commit()
        finally:
            conn.close()
        writer = sqlite3.connect(str(store.db_path), check_same_thread=False)
        writer.execute("BEGIN IMMEDIATE")
        found = []

        def look_up():
            found.append(store.find_by_provenance("unique-hash"))

        lookup = threading.Thread(target=look_up)
        try:
            lookup.start()
            lookup.join(timeout=10)
            assert not lookup.is_alive(), "the lookup is waiting on the writer's lock"
        finally:
            writer.rollback()
            writer.close()
            lookup.join()

        assert found[0] is not None and found[0].id == "test-id"
        assert store.get_artifact("test-id", version) is not None


class TestBlobIO:
    def test_write_and_read_blob(self, store):
        version = store.create_artifact("test-id", "hash123")
        data = b"test arrow data"

        store.write_blob("test-id", version, data)
        result = store.read_blob("test-id", version)

        assert result == data

    def test_read_nonexistent_blob(self, store):
        result = store.read_blob("nonexistent", 1)
        assert result is None

    def test_blob_exists(self, store):
        version = store.create_artifact("test-id", "hash123")

        assert store.blob_exists("test-id", version) is False

        store.write_blob("test-id", version, b"data")

        assert store.blob_exists("test-id", version) is True

    def test_write_blob_atomic(self, store, artifact_dir):
        """Blob writes are atomic (no partial writes)."""
        version = store.create_artifact("test-id", "hash123")
        data = b"x" * 10000

        store.write_blob("test-id", version, data)

        temp_files = list(artifact_dir.glob("**/*.tmp"))
        assert len(temp_files) == 0

        assert store.read_blob("test-id", version) == data

    def test_an_attempt_that_was_not_promoted_loses_its_bytes(self, backend_store):
        version = backend_store.create_artifact("built", "prov-built")
        backend_store.write_blob("built", version, _ipc_bytes(1), attempt=_WINNER)
        backend_store.write_blob("built", version, _ipc_bytes(2), attempt=_LOSER)
        backend_store.finalize_artifact("built", version, "{}", 1, 10, blob_attempt=_WINNER)

        backend_store.delete_attempt_blob("built", version, _LOSER)

        assert not backend_store.blob_exists("built", version, attempt=_LOSER)
        assert backend_store.read_blob("built", version) == _ipc_bytes(1)

    def test_the_attempt_the_version_was_promoted_from_keeps_its_bytes(self, backend_store):
        # Two finalize requests under one lease share an attempt id; the second one's
        # cleanup must not take the bytes the first one published.
        version = backend_store.create_artifact("built", "prov-built")
        backend_store.write_blob("built", version, _ipc_bytes(1), attempt=_WINNER)
        backend_store.finalize_artifact("built", version, "{}", 1, 10, blob_attempt=_WINNER)

        backend_store.delete_attempt_blob("built", version, _WINNER)

        assert backend_store.read_blob("built", version) == _ipc_bytes(1)

    def test_a_digest_absent_from_an_older_row_is_computed_and_recorded(self, backend_store):
        version = _finished(backend_store, "older", "prov-older")
        conn = backend_store._get_connection()
        try:
            conn.execute("UPDATE artifact_versions SET content_sha256 = NULL")
            conn.commit()
        finally:
            conn.close()
        expected = hashlib.sha256(_ipc_bytes(1)).hexdigest()

        assert backend_store.content_digest("older", version) == expected
        assert backend_store.get_artifact("older", version).content_sha256 == expected
        # Recorded: with the bytes gone, the row still answers.
        backend_store.blob_store.delete_blob("older", version)
        assert backend_store.content_digest("older", version) == expected

    def test_no_digest_without_an_artifact_or_its_bytes(self, backend_store):
        version = _finished(backend_store, "empty", "prov-empty")
        # An older row, which recorded no digest, whose bytes are gone.
        conn = backend_store._get_connection()
        try:
            conn.execute("UPDATE artifact_versions SET content_sha256 = NULL")
            conn.commit()
        finally:
            conn.close()
        backend_store.blob_store.delete_blob("empty", version)

        assert backend_store.content_digest("empty", version) is None
        assert backend_store.content_digest("missing", 1) is None

    def test_a_verified_read_returns_bytes_that_match_their_digest(self, backend_store):
        version = _finished(backend_store, "kept", "prov-kept")

        assert backend_store.read_blob("kept", version, verify=True) == _ipc_bytes(1)

    def test_a_verified_read_refuses_bytes_changed_in_place(self, backend_store):
        version = _finished(backend_store, "changed", "prov-changed")
        backend_store.blob_store.write_blob("changed", version, _ipc_bytes(2))

        with pytest.raises(BlobNotVerified, match="hash to"):
            backend_store.read_blob("changed", version, verify=True)
        # Unverified, the read is as before.
        assert backend_store.read_blob("changed", version) == _ipc_bytes(2)

    def test_a_verified_read_refuses_a_version_that_records_no_digest(self, backend_store):
        version = _finished(backend_store, "older", "prov-older")
        conn = backend_store._get_connection()
        try:
            conn.execute("UPDATE artifact_versions SET content_sha256 = NULL")
            conn.commit()
        finally:
            conn.close()

        with pytest.raises(BlobNotVerified, match="no digest"):
            backend_store.read_blob("older", version, verify=True)

    def test_a_verified_read_checks_the_bytes_another_version_stored(self, backend_store):
        # Equal bytes are stored once: the second version reads the first one's.
        first = _finished(backend_store, "first", "prov-first")
        second = _finished(backend_store, "second", "prov-second")
        assert backend_store._blob_key("second", second) == ("first", first)
        assert backend_store.read_blob("second", second, verify=True) == _ipc_bytes(1)

        backend_store.blob_store.write_blob("first", first, _ipc_bytes(3))
        with pytest.raises(BlobNotVerified):
            backend_store.read_blob("second", second, verify=True)

    def test_a_verified_read_follows_a_pointer_to_its_canonical(self, backend_store):
        # Another id finishing the same computation is superseded onto the first.
        canonical = _finished(backend_store, "canonical", "prov-same")
        pointer = _finished(backend_store, "pointer", "prov-same")
        assert backend_store.get_artifact("pointer", pointer).state == "superseded"
        assert backend_store.read_blob("pointer", pointer, verify=True) == _ipc_bytes(1)

        backend_store.blob_store.write_blob("canonical", canonical, _ipc_bytes(2))
        with pytest.raises(BlobNotVerified, match="hash to"):
            backend_store.read_blob("pointer", pointer, verify=True)

    def test_a_pointer_made_before_its_canonical_had_a_digest_checks_the_canonicals(
        self, backend_store
    ):
        canonical = _finished(backend_store, "canonical", "prov-same")
        pointer = _finished(backend_store, "pointer", "prov-same")
        conn = backend_store._get_connection()
        try:
            conn.execute("UPDATE artifact_versions SET content_sha256 = NULL")
            conn.commit()
        finally:
            conn.close()
        backend_store.content_digest("canonical", canonical)

        assert backend_store.read_blob("pointer", pointer, verify=True) == _ipc_bytes(1)

    def test_a_verified_read_of_missing_bytes_is_none(self, backend_store):
        version = _finished(backend_store, "gone", "prov-gone")
        backend_store.blob_store.delete_blob("gone", version)

        assert backend_store.read_blob("gone", version, verify=True) is None

    def test_a_verified_read_refuses_a_version_still_building(self, backend_store):
        version = backend_store.create_artifact("building", "prov-building")
        backend_store.write_blob("building", version, _ipc_bytes(1))

        with pytest.raises(BlobNotVerified, match="is building"):
            backend_store.read_blob("building", version, verify=True)

    def test_a_verified_read_of_a_version_with_no_row_is_none(self, backend_store):
        # Bytes a failed delete left behind belong to no version.
        backend_store.blob_store.write_blob("orphan", 1, _ipc_bytes(1))

        assert backend_store.read_blob("orphan", 1, verify=True) is None

    def test_an_attempt_is_not_read_verified(self, backend_store):
        version = backend_store.create_artifact("built", "prov-built")
        backend_store.write_blob("built", version, _ipc_bytes(1), attempt=_WINNER)

        with pytest.raises(ValueError, match="attempt"):
            backend_store.read_blob("built", version, attempt=_WINNER, verify=True)


_WINNER = "a" * 32
_LOSER = "b" * 32


class TestNamePointers:
    def test_set_and_resolve_name(self, store):
        version = store.create_artifact("test-id", "hash123")
        store.write_blob("test-id", version, b"bytes")
        store.finalize_artifact("test-id", version, "{}", 100, 1000)

        store.set_name("my-artifact", "test-id", version)

        resolved = store.resolve_name("my-artifact")
        assert resolved is not None
        assert resolved.id == "test-id"
        assert resolved.version == version

    def test_resolve_nonexistent_name(self, store):
        resolved = store.resolve_name("nonexistent")
        assert resolved is None

    def test_set_name_requires_ready(self, store):
        version = store.create_artifact("test-id", "hash123")
        # Not finalized

        with pytest.raises(ValueError) as exc_info:
            store.set_name("my-artifact", "test-id", version)
        assert "not readable" in str(exc_info.value)

    def test_set_name_accepts_a_superseded_current_value(self, store):
        """An id overtaken by another id's run keeps a current value, which can be named."""
        _make_ready_artifact(store, "theirs", "prov-x")
        _make_ready_artifact(store, "mine", "prov-x")
        assert store.get_artifact("mine", 1).state == "superseded"

        store.set_name("my-artifact", "mine", 1)

        resolved = store.resolve_name("my-artifact")
        assert (resolved.id, resolved.version) == ("mine", 1)

    def test_set_name_requires_exists(self, store):
        with pytest.raises(ValueError) as exc_info:
            store.set_name("my-artifact", "nonexistent", 1)
        assert "not found" in str(exc_info.value)

    def test_update_name(self, store):
        v1 = store.create_artifact("test-id", "hash1")
        store.write_blob("test-id", v1, b"bytes")
        store.finalize_artifact("test-id", v1, "{}", 100, 1000)
        store.set_name("my-artifact", "test-id", v1)

        v2 = store.create_artifact("test-id", "hash2")
        store.write_blob("test-id", v2, b"bytes")
        store.finalize_artifact("test-id", v2, "{}", 200, 2000)
        store.set_name("my-artifact", "test-id", v2)

        resolved = store.resolve_name("my-artifact")
        assert resolved.version == v2

    def test_get_name(self, store):
        version = store.create_artifact("test-id", "hash123")
        store.write_blob("test-id", version, b"bytes")
        store.finalize_artifact("test-id", version, "{}", 100, 1000)
        store.set_name("my-artifact", "test-id", version)

        name_info = store.get_name("my-artifact")
        assert name_info is not None
        assert name_info.name == "my-artifact"
        assert name_info.artifact_id == "test-id"
        assert name_info.version == version
        assert name_info.updated_at > 0

    def test_delete_name(self, store):
        version = store.create_artifact("test-id", "hash123")
        store.write_blob("test-id", version, b"bytes")
        store.finalize_artifact("test-id", version, "{}", 100, 1000)
        store.set_name("my-artifact", "test-id", version)

        assert store.delete_name("my-artifact") is True
        assert store.resolve_name("my-artifact") is None

    def test_delete_nonexistent_name(self, store):
        assert store.delete_name("nonexistent") is False

    def test_list_names(self, store):
        for i in range(3):
            v = store.create_artifact(f"id-{i}", f"hash-{i}")
            store.write_blob(f"id-{i}", v, b"bytes")
            store.finalize_artifact(f"id-{i}", v, "{}", i * 100, i * 1000)
            store.set_name(f"name-{i}", f"id-{i}", v)

        names = store.list_names()
        assert len(names) == 3
        assert [n.name for n in names] == ["name-0", "name-1", "name-2"]

    def test_listing_every_name_spans_tenants_in_name_order(self, backend_store):
        for artifact_id, tenant, name in (("mine", None, "zeta"), ("theirs", "acme", "alpha")):
            version = _finished(backend_store, artifact_id, f"prov-{artifact_id}", tenant=tenant)
            backend_store.set_name(name, artifact_id, version, tenant=tenant)

        assert [(n.name, n.artifact_id, n.tenant) for n in backend_store.list_all_names()] == [
            ("alpha", "theirs", "acme"),
            ("zeta", "mine", None),
        ]
        assert [n.name for n in backend_store.list_names()] == ["zeta"]

    def test_a_name_s_status_is_its_version_and_what_it_read(self, backend_store):
        read = {"vestigo://artifact/up@v=1": "up@v=1"}
        version = _finished(
            backend_store, "model", "prov-model", input_versions=read, tenant="acme"
        )
        backend_store.set_name("best", "model", version, tenant="acme")

        status = backend_store.get_name_status("best", tenant="acme")

        assert status == NameStatus(
            name="best",
            artifact_uri=f"vestigo://artifact/model@v={version}",
            artifact_id="model",
            version=version,
            state="ready",
            updated_at=backend_store.get_name("best", tenant="acme").updated_at,
            input_versions=read,
        )
        assert backend_store.get_name_status("best") is None
        assert backend_store.get_name_status("other", tenant="acme") is None

    def test_a_name_s_status_without_recorded_reads_has_an_empty_mapping(self, backend_store):
        version = _finished(backend_store, "plain", "prov-plain")
        backend_store.set_name("plain", "plain", version)

        assert backend_store.get_name_status("plain").input_versions == {}


class TestCleanup:
    def test_cleanup_failed(self, store, artifact_dir):
        """Cleanup removes failed artifacts older than max age."""
        version = store.create_artifact("test-id", "hash123")
        store.write_blob("test-id", version, b"data")
        store.fail_artifact("test-id", version)

        # Too recent to clean up yet.
        count = store.cleanup_failed(max_age_seconds=3600)
        assert count == 0

        count = store.cleanup_failed(max_age_seconds=0)
        assert count == 1

        assert store.get_artifact("test-id", version) is None
        assert store.blob_exists("test-id", version) is False

    def test_cleanup_failed_takes_a_failed_build_row_with_it(self, store):
        """A server build that failed leaves a build row, whose foreign key refused the delete."""
        builds = BuildStore(store.db_path, dialect=store.dialect)
        version = store.create_artifact("built", "hash-built")
        builds.create_build("build-1", "built", version, "exec@v1")
        builds.fail_build("build-1", "boom")
        store.fail_artifact("built", version)

        assert store.cleanup_failed(max_age_seconds=-10) == 1
        assert store.get_artifact("built", version) is None
        assert builds.get_build("build-1") is None

    def test_cleanup_failed_leaves_the_top_version_while_a_lower_one_stays(self, store):
        """Otherwise the next create reuses the number, as the sweep's gap rule prevents."""
        store.create_artifact("model", "prov-1")
        store.write_blob("model", 1, b"bytes")
        store.finalize_artifact("model", 1, "{}", 1, 10)
        failed = store.create_artifact("model", "prov-2")
        store.fail_artifact("model", failed)
        assert failed == 2

        assert store.cleanup_failed(max_age_seconds=-10) == 0
        assert store.get_artifact("model", 2).state == "failed"
        assert store.create_artifact("model", "prov-3") == 3

        store.fail_artifact("model", 3)
        assert store.cleanup_failed(max_age_seconds=-10) == 1
        assert store.get_artifact("model", 2) is None
        assert store.get_artifact("model", 3).state == "failed"

    @staticmethod
    def _before_the_lock(monkeypatch, write) -> None:
        """Run *write* between cleanup's read of the failed rows and its batch's locks."""
        lock = ArtifactStore._cleanup_failed_batch

        def write_then_lock(self, *args):
            write()
            return lock(self, *args)

        monkeypatch.setattr(ArtifactStore, "_cleanup_failed_batch", write_then_lock)

    @staticmethod
    def _filled(store, version: int):
        """An import of a ready result into the failed row ``x@v=version``."""
        data = _ipc_bytes(2)
        record = replace(
            store.get_artifact("x", version),
            state="ready",
            byte_size=len(data),
            content_sha256=hashlib.sha256(data).hexdigest(),
            schema_json="{}",
            row_count=2,
        )
        return lambda: store.import_artifact(record, data), data

    def test_cleanup_failed_spares_a_row_an_import_filled_after_its_read(
        self, backend_store, monkeypatch
    ):
        """Filled in, the row is a ready version whose bytes are under the import's key."""
        store = backend_store
        store.fail_artifact("x", store.create_artifact("x", "prov-x"))
        fill, data = self._filled(store, 1)
        self._before_the_lock(monkeypatch, fill)

        assert store.cleanup_failed(max_age_seconds=-10) == 0
        assert store.get_artifact("x", 1).state == "ready"
        assert store.read_blob("x", 1) == data

    def test_cleanup_failed_keeps_the_top_failed_version_over_one_an_import_filled(
        self, backend_store, monkeypatch
    ):
        """The gap rule runs on the rows still failed once locked, or v2 is handed out twice."""
        store = backend_store
        for provenance in ("prov-1", "prov-2"):
            store.fail_artifact("x", store.create_artifact("x", provenance))
        fill, _ = self._filled(store, 1)
        self._before_the_lock(monkeypatch, fill)

        assert store.cleanup_failed(max_age_seconds=-10) == 0
        assert store.get_artifact("x", 2).state == "failed"
        assert store.create_artifact("x", "prov-3") == 3

    def test_cleanup_failed_spares_a_younger_row_put_at_a_key_it_read(
        self, backend_store, monkeypatch
    ):
        """Deleted and put back since the read (only an import, which keeps its version,
        can reuse a number), the key holds a row too young to go."""
        store = backend_store
        store.fail_artifact("x", store.create_artifact("x", "prov-1"))
        conn = store._get_connection()
        conn.execute("UPDATE artifact_versions SET created_at = created_at - 7200")
        conn.commit()
        conn.close()

        def fail_anew():
            # The younger row, as such an import leaves it once it fails.
            conn = store._get_connection()
            conn.execute(
                "UPDATE artifact_versions SET provenance_hash = 'prov-2', created_at = ? "
                "WHERE id = 'x' AND version = 1",
                (time.time(),),
            )
            conn.commit()
            conn.close()

        self._before_the_lock(monkeypatch, fail_anew)

        assert store.cleanup_failed(max_age_seconds=3600) == 0
        assert store.get_artifact("x", 1).provenance_hash == "prov-2"

    def test_cleanup_failed_keeps_a_root_retained_after_its_read(self, backend_store, monkeypatch):
        store = backend_store
        store.fail_artifact("x", store.create_artifact("x", "prov-x"))
        self._before_the_lock(monkeypatch, lambda: store.retain("x", 1, kind="pin", holder="h"))

        assert store.cleanup_failed(max_age_seconds=-10) == 0
        assert store.get_artifact("x", 1).state == "failed"
        assert store.retention_roots("x", 1)

    def test_cleanup_failed_spares_a_version_a_requirer_needs(self, backend_store):
        """Taken, the requirer would point at a hole the next version of x could fill."""
        store = backend_store
        store.fail_artifact("x", store.create_artifact("x", "prov-x"))
        _make_ready_artifact(store, "y", "prov-y")
        store.require("y", 1, [("x", 1)])

        assert store.cleanup_failed(max_age_seconds=-10) == 0
        assert store.get_artifact("x", 1).state == "failed"

    def test_cleanup_failed_spares_a_version_a_failed_requirer_requires(self, backend_store):
        """The gap rule keeps z@2, and an import may yet fill it, edges and all."""
        store = backend_store
        store.fail_artifact("x", store.create_artifact("x", "prov-x"))
        _make_ready_artifact(store, "z", "prov-z1")
        store.fail_artifact("z", store.create_artifact("z", "prov-z2", requires=[("x", 1)]))

        assert store.cleanup_failed(max_age_seconds=-10) == 0
        assert store.get_artifact("x", 1).state == "failed"

    def test_cleanup_failed_spares_a_version_another_tenant_requires(self, backend_store):
        """Taken, x's last row goes, and the requirer's own tenant may make x@1 anew."""
        store = backend_store
        store.fail_artifact("x", store.create_artifact("x", "prov-x", tenant="acme"), tenant="acme")
        store.create_artifact("y", "prov-y", tenant="other", requires=[("x", 1)])

        assert store.cleanup_failed(max_age_seconds=-10) == 0
        assert store.get_artifact("x", 1).state == "failed"

    def test_cleanup_failed_ends_a_batch_when_its_time_is_up(self, backend_store, monkeypatch):
        """A batch holds hold writers off, so it stops at the sweep's cap and the next one
        goes on from there, at least one row each."""
        store = backend_store
        for artifact_id in ("a", "b", "c"):
            store.fail_artifact(artifact_id, store.create_artifact(artifact_id, "prov"))
        monkeypatch.setattr(store_module, "_GC_BATCH_SECONDS", 0.0)
        batches = []
        batch = ArtifactStore._cleanup_failed_batch

        def counted(self, keys, cutoff):
            batches.append(keys)
            return batch(self, keys, cutoff)

        monkeypatch.setattr(ArtifactStore, "_cleanup_failed_batch", counted)

        assert store.cleanup_failed(max_age_seconds=-10) == 3
        assert [keys[0] for keys in batches] == [("a", 1), ("b", 1), ("c", 1)]

    def test_cleanup_preserves_ready(self, store):
        version = store.create_artifact("test-id", "hash123")
        store.write_blob("test-id", version, b"bytes")
        store.finalize_artifact("test-id", version, "{}", 100, 1000)

        # Ready artifacts survive even with 0 age.
        count = store.cleanup_failed(max_age_seconds=0)
        assert count == 0
        assert store.get_artifact("test-id", version) is not None


class TestStats:
    def test_stats_empty(self, store):
        stats = store.stats()
        assert stats["total_versions"] == 0
        assert stats["ready_versions"] == 0
        assert stats["building_versions"] == 0
        assert stats["failed_versions"] == 0
        assert stats["total_bytes"] == 0
        assert stats["total_rows"] == 0
        assert stats["name_count"] == 0

    def test_stats_with_data(self, store):
        v1 = store.create_artifact("id-1", "hash1")
        store.write_blob("id-1", v1, b"bytes")
        store.finalize_artifact("id-1", v1, "{}", 100, 1000)

        store.create_artifact("id-2", "hash2")

        v3 = store.create_artifact("id-3", "hash3")
        store.fail_artifact("id-3", v3)

        store.set_name("my-name", "id-1", v1)

        stats = store.stats()
        assert stats["total_versions"] == 3
        assert stats["ready_versions"] == 1
        assert stats["building_versions"] == 1
        assert stats["failed_versions"] == 1
        assert stats["total_bytes"] == 1000
        assert stats["total_rows"] == 100
        assert stats["name_count"] == 1

    def test_byte_totals_count_what_versions_still_hold_as_the_sweep_does(self, store):
        """An older version a refresh superseded keeps its bytes until a sweep takes them."""
        for size in (1000, 300):
            version = store.create_artifact("id-1", "hash1")
            store.write_blob("id-1", version, b"bytes")
            store.finalize_artifact("id-1", version, "{}", 1, size)
        store.create_artifact("id-2", "hash1")
        store.finalize_artifact("id-2", 1, "{}", 1, 300)  # reads id-1@v=2's bytes

        swept = store.garbage_collect(dry_run=True)["store_bytes"]
        assert store.stats()["total_bytes"] == swept == 1300
        assert store.get_usage()["total_bytes"] == 1300

    def test_superseded_versions_are_counted_so_the_states_add_up(self, store):
        """A refresh and a dedup each leave a superseded version, which no other count holds."""
        for _ in range(2):
            version = store.create_artifact("id-1", "hash1")
            store.write_blob("id-1", version, b"bytes")
            store.finalize_artifact("id-1", version, "{}", 1, 10)
        store.create_artifact("id-2", "hash1")
        store.finalize_artifact("id-2", 1, "{}", 1, 10)
        store.create_artifact("id-3", "hash3")

        for counts in (store.stats(), store.get_usage()):
            assert counts["superseded_versions"] == 2
            assert counts["total_versions"] == sum(
                counts[f"{state}_versions"]
                for state in ("ready", "building", "superseded", "failed")
            )

    def test_name_prefix_treats_an_underscore_literally(self, store):
        for name, artifact_id in (("taxi_model", "a"), ("taxi/model", "b")):
            version = store.create_artifact(artifact_id, f"hash-{artifact_id}")
            store.write_blob(artifact_id, version, b"bytes")
            store.finalize_artifact(artifact_id, version, "{}", 1, 1)
            store.set_name(name, artifact_id, version)

        assert [a.id for a in store.list_artifacts(name_prefix="taxi_")] == ["a"]


def _ipc_bytes(num_rows: int) -> bytes:
    """A single valid Arrow IPC stream with ``num_rows`` rows."""
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, pa.schema([("id", pa.int64())])) as writer:
        writer.write_batch(pa.RecordBatch.from_pydict({"id": list(range(num_rows))}))
    return sink.getvalue().to_pybytes()


class TestExcludeIdPrefix:
    """A consumer's bookkeeping rows, left out by id prefix before a page or a total is cut."""

    @pytest.fixture
    def store(self, backend_store):
        return backend_store

    @staticmethod
    def _ready(store, artifact_id, rows=10, size=100):
        version = store.create_artifact(artifact_id, f"hash-{artifact_id}")
        store.write_blob(artifact_id, version, b"bytes")
        store.finalize_artifact(artifact_id, version, "{}", rows, size)
        return version

    def test_the_page_is_cut_after_the_excluded_rows_go(self, store):
        for i in range(3):
            self._ready(store, f"result-{i}")
            self._ready(store, f"book_{i}")

        pages = [
            store.list_artifacts(limit=2, offset=offset, exclude_id_prefix="book_")
            for offset in (0, 2)
        ]

        assert [len(page) for page in pages] == [2, 1]
        assert sorted(v.id for page in pages for v in page) == ["result-0", "result-1", "result-2"]

    def test_the_prefix_is_literal(self, store):
        # As a LIKE pattern unescaped, "b_" would match "bx" and "%" every id.
        for artifact_id in ("bx", "b_y", "100%", "100x"):
            self._ready(store, artifact_id)

        assert {v.id for v in store.list_artifacts(exclude_id_prefix="b_")} == {
            "bx",
            "100%",
            "100x",
        }
        assert {v.id for v in store.list_artifacts(exclude_id_prefix="100%")} == {
            "bx",
            "b_y",
            "100x",
        }

    def test_every_prefix_filter_is_exact_about_case(self, store):
        # SQLite's LIKE folds ASCII case; Postgres's does not.
        for artifact_id in ("run_a", "Run_b", "RUN_c", "keep"):
            store.set_name(f"shelf/{artifact_id}", artifact_id, self._ready(store, artifact_id))
        store.set_name("Shelf/other", "keep", 1)

        assert {v.id for v in store.list_artifacts(exclude_id_prefix="run_")} == {
            "Run_b",
            "RUN_c",
            "keep",
        }
        assert store.stats(exclude_id_prefix="run_")["total_versions"] == 3
        assert [v.id for v in store.list_latest_by_id_prefix("run_")] == ["run_a"]
        assert [v.id for v in store.list_versions_by_id_prefix("Run_")] == ["Run_b"]
        assert {v.id for v in store.list_artifacts(name_prefix="shelf/")} == {
            "run_a",
            "Run_b",
            "RUN_c",
            "keep",
        }
        assert [v.id for v in store.list_artifacts(name_prefix="Shelf/")] == ["keep"]

    def test_an_empty_prefix_excludes_nothing_and_lists_nothing(self, store):
        self._ready(store, "keep")

        assert [v.id for v in store.list_artifacts(exclude_id_prefix="")] == ["keep"]
        assert store.stats(exclude_id_prefix="")["total_versions"] == 1
        for listing in (store.list_versions_by_id_prefix, store.list_latest_by_id_prefix):
            with pytest.raises(ValueError, match="prefix is required"):
                listing("")

    def test_the_bytes_an_included_copy_reads_from_an_excluded_one_are_counted(self, store):
        for artifact_id in ("book_holder", "copy", "other_copy"):
            version = store.create_artifact(artifact_id, "same-hash")
            store.write_blob(artifact_id, version, b"bytes")
            store.finalize_artifact(artifact_id, version, "{}", 1, 100)
        assert store.get_artifact("copy", 1).state == "superseded"

        assert store.stats(exclude_id_prefix="book_")["total_bytes"] == 100
        assert store.stats(exclude_id_prefix="copy")["total_bytes"] == 100
        assert store.stats(tenant="t", exclude_id_prefix="book_")["total_bytes"] == 100
        assert (
            store.stats(tenant="t", include_tenantless=False, exclude_id_prefix="book_")[
                "total_bytes"
            ]
            == 0
        )

    def test_a_name_filter_leaves_them_out_too(self, store):
        for artifact_id in ("result", "book_1"):
            store.set_name(f"shelf/{artifact_id}", artifact_id, self._ready(store, artifact_id))

        listed = store.list_artifacts(name_prefix="shelf/", exclude_id_prefix="book_")

        assert [v.id for v in listed] == ["result"]

    def test_the_totals_leave_them_out_and_count_every_name(self, store):
        self._ready(store, "result")
        self._ready(store, "book_1", rows=7, size=70)
        store.fail_artifact("book_2", store.create_artifact("book_2", "hash-book_2"))
        store.create_artifact("book_3", "hash-book_3")
        store.set_name("named-book", "book_1", 1)

        stats = store.stats(exclude_id_prefix="book_")

        assert {key: stats[key] for key in stats if key.endswith("_versions")} == {
            "total_versions": 1,
            "ready_versions": 1,
            "building_versions": 0,
            "superseded_versions": 0,
            "failed_versions": 0,
        }
        assert (stats["total_bytes"], stats["total_rows"], stats["name_count"]) == (100, 10, 1)

    def test_a_tenant_and_a_prefix_apply_together(self, store):
        for tenant, artifact_id in (("a", "result"), ("a", "book_1"), ("b", "other")):
            version = store.create_artifact(artifact_id, f"hash-{artifact_id}", tenant=tenant)
            store.write_blob(artifact_id, version, b"bytes")
            store.finalize_artifact(artifact_id, version, "{}", 1, 1)

        stats = store.stats(tenant="a", exclude_id_prefix="book_")

        assert stats["total_versions"] == 1


class TestForeignKeyEnforcement:
    """Declared foreign keys are enforced, and deletes clean up so enforcement does not break
    collection.

    SQLite ignores FOREIGN KEY clauses unless ``PRAGMA foreign_keys=ON`` is set per connection;
    Postgres always enforces them.
    """

    def _ready(self, store, artifact_id, provenance):
        version = store.create_artifact(artifact_id, provenance)
        store.blob_store.write_blob(artifact_id, version, b"x")
        store.finalize_artifact(artifact_id, version, "{}", 1, 1)
        return version

    def test_a_name_cannot_point_at_a_version_that_does_not_exist(self, store):
        conn = store._get_connection()
        try:
            with pytest.raises(store.dialect.integrity_error):
                conn.execute(
                    "INSERT INTO artifact_names (name, artifact_id, version, updated_at, tenant) "
                    "VALUES (?, ?, ?, ?, ?)",
                    ("ghost", "art-missing", 1, 0.0, ""),
                )
                conn.commit()
        finally:
            conn.close()

    def test_a_version_cannot_be_deleted_out_from_under_its_name(self, store):
        self._ready(store, "art-1", "prov-a")
        store.set_name("team/model", "art-1", 1)

        conn = store._get_connection()
        try:
            with pytest.raises(store.dialect.integrity_error):
                conn.execute(
                    "DELETE FROM artifact_versions WHERE id = ? AND version = ?", ("art-1", 1)
                )
                conn.commit()
        finally:
            conn.close()

        assert store.get_artifact("art-1", 1) is not None

    def test_delete_artifact_takes_the_build_row_with_it(self, tmp_path, store):
        builds = BuildStore(store.db_path)
        self._ready(store, "art-1", "prov-a")
        builds.create_build("build-1", "art-1", 1, "exec@v1")

        # Without the cascade this raises: every server-built artifact has a
        # build row, so the foreign key would make it undeletable.
        assert store.delete_artifact("art-1", 1) is True
        assert builds.get_build("build-1") is None

    def test_garbage_collect_takes_build_rows_with_it(self, tmp_path, store):
        builds = BuildStore(store.db_path)
        self._ready(store, "art-1", "prov-a")
        self._ready(store, "art-1", "prov-b")
        builds.create_build("build-1", "art-1", 1, "exec@v1")
        # Age v1 past the cutoff; v2 stays as the artifact's current value.
        conn = store._get_connection()
        try:
            conn.execute(
                "UPDATE artifact_versions SET created_at = 0, last_used_at = 0 "
                "WHERE id = ? AND version = 1",
                ("art-1",),
            )
            conn.commit()
        finally:
            conn.close()

        stats = store.garbage_collect(max_idle_days=1.0)

        assert stats["deleted_count"] == 1
        assert store.get_artifact("art-1", 1) is None
        assert builds.get_build("build-1") is None


class TestVersionPromotion:
    """Re-pointing ``latest`` at a result the artifact already holds.

    Consumers read through ``get_latest_version``, so returning to a previous provenance is a cache
    hit only if promotion re-records the older version.
    """

    def _ready(self, store, artifact_id, provenance, blob):
        version = store.create_artifact(artifact_id, provenance)
        store.blob_store.write_blob(artifact_id, version, blob)
        store.finalize_artifact(artifact_id, version, "{}", 1, len(blob))
        return version

    def test_finds_a_superseded_version_of_the_same_artifact(self, store):
        # v1 is superseded by the time we look for it: an intervening rebuild
        # under the same provenance demotes it. That row is the one worth
        # finding, so the search cannot be restricted to ready.
        self._ready(store, "art-1", "prov-a", b"a1")
        self._ready(store, "art-1", "prov-a", b"a2")
        assert store.get_artifact("art-1", 1).state == "superseded"

        found = store.find_version_by_provenance("art-1", "prov-a")
        assert found is not None
        assert found.version == 2

    def test_does_not_reach_into_another_artifact(self, store):
        # find_by_provenance answers "does anyone hold this"; this answers
        # "does *this* artifact hold it", and must not confuse the two.
        self._ready(store, "art-other", "prov-a", b"a1")

        assert store.find_version_by_provenance("art-1", "prov-a") is None

    def test_promotion_makes_an_older_version_current(self, store):
        self._ready(store, "art-1", "prov-a", b"first")
        self._ready(store, "art-1", "prov-b", b"second")
        assert store.get_latest_version("art-1").provenance_hash == "prov-b"

        promoted = store.promote_version("art-1", 1)

        assert promoted is not None
        assert promoted.id == "art-1"
        assert promoted.version == 3
        assert promoted.provenance_hash == "prov-a"
        # What a consumer sees, which is the whole point.
        latest = store.get_latest_version("art-1")
        assert latest.version == 3
        assert latest.provenance_hash == "prov-a"
        assert store.read_blob("art-1", 3) == b"first"
        # And the row it was copied from steps aside, exactly as a rebuild
        # under the same provenance would leave it.
        assert store.get_artifact("art-1", 1).state == "superseded"

    def test_promotion_reports_failure_when_the_blob_is_gone(self, store):
        # A GC pass can take the blob while the row survives. The caller falls
        # back to recomputing, so this must say so rather than register a
        # version pointing at nothing.
        self._ready(store, "art-1", "prov-a", b"first")
        self._ready(store, "art-1", "prov-b", b"second")
        store.blob_store.delete_blob("art-1", 1)

        assert store.promote_version("art-1", 1) is None
        assert store.get_latest_version("art-1").provenance_hash == "prov-b"
        # And nothing was registered on the way out: opening the source before
        # inserting the row is what keeps a failed promotion from stranding a
        # building version that points at no blob.
        assert store.get_artifact("art-1", 3) is None

    def test_promotion_refuses_a_version_that_was_never_ready(self, store):
        # A building row may be a partial or abandoned write and a failed one
        # was rejected on purpose. Neither is a result to make current.
        self._ready(store, "art-1", "prov-a", b"first")
        building = store.create_artifact("art-1", "prov-c")
        store.blob_store.write_blob("art-1", building, b"partial")

        assert store.promote_version("art-1", building) is None
        assert store.get_latest_version("art-1").provenance_hash == "prov-a"

    def test_lookup_does_not_cross_tenants(self, store):
        # An artifact id is not an isolation boundary, so a tenantless lookup must not
        # select a row another tenant wrote (why find_by_provenance is tenant-scoped).
        version = store.create_artifact("art-1", "prov-a", tenant="acme")
        store.blob_store.write_blob("art-1", version, b"theirs")
        store.finalize_artifact("art-1", version, "{}", 1, 6)

        assert store.find_version_by_provenance("art-1", "prov-a") is None
        assert store.find_version_by_provenance("art-1", "prov-a", tenant="acme") is not None

    def test_promotion_copies_a_blob_larger_than_one_stream_chunk(self, store):
        # The copy is streamed rather than read into memory; a payload spanning
        # several chunks is what tells a chunk-boundary bug from a working one.
        payload = bytes(range(256)) * ((BLOB_STREAM_CHUNK_BYTES * 2) // 256 + 3)
        self._ready(store, "art-1", "prov-a", payload)
        self._ready(store, "art-1", "prov-b", b"small")

        promoted = store.promote_version("art-1", 1)

        assert promoted is not None
        assert store.read_blob("art-1", promoted.version) == payload
        assert promoted.byte_size == len(payload)

    def test_promotion_carries_requirements_minted_and_computation(self, store):
        """A promoted folder manifest requires its files, or a sweep takes them from
        under the current value; the copy stays minted and keeps its computation, but
        names no release: the promote is not part of one (audit SL-3)."""
        store.create_artifact("file-1", "prov-f", minted=True)
        store.blob_store.write_blob("file-1", 1, b"file")
        store.finalize_artifact("file-1", 1, "{}", 1, 4)
        manifest = store.create_artifact(
            "manifest", "prov-m", requires=[("file-1", 1)], computation_key="comp-1"
        )
        conn = store._get_connection()
        conn.execute("UPDATE artifact_versions SET release_id = 'rel-1' WHERE id = 'manifest'")
        conn.commit()
        conn.close()
        store.blob_store.write_blob("manifest", manifest, b"m")
        store.finalize_artifact("manifest", manifest, "{}", 1, 1)
        self._ready(store, "manifest", "prov-m2", b"m2")

        promoted = store.promote_version("manifest", manifest)

        assert (promoted.version, promoted.release_id, promoted.computation_key) == (
            3,
            None,
            "comp-1",
        )
        conn = store._get_connection()
        try:
            edges = conn.execute(
                "SELECT from_version, to_artifact_id, to_version FROM retention_edges "
                "WHERE from_artifact_id = 'manifest' ORDER BY from_version"
            ).fetchall()
        finally:
            conn.close()
        assert [tuple(e) for e in edges] == [(1, "file-1", 1), (3, "file-1", 1)]
        assert store.requirements_met(promoted)
        # A minted id stays minted through a promotion, as through a create.
        assert store.promote_version("file-1", 1).version == 2
        conn = store._get_connection()
        try:
            minted = conn.execute(
                "SELECT minted FROM artifact_versions WHERE id = 'file-1' AND version = 2"
            ).fetchone()["minted"]
        finally:
            conn.close()
        assert minted == 1
        _idle_everything(store)
        store.garbage_collect(max_idle_days=0, keep_superseded=0)
        assert store.get_latest_version("manifest").version == 3
        assert store.get_artifact("file-1", 1) is not None

    def test_promotion_refuses_an_id_another_tenant_holds(self, store):
        version = store.create_artifact("art-1", "prov-a", tenant="acme")
        store.blob_store.write_blob("art-1", version, b"theirs")
        store.finalize_artifact("art-1", version, "{}", 1, 6)

        with pytest.raises(ArtifactIdTaken, match="another tenant"):
            store.promote_version("art-1", version, tenant="globex")
        with pytest.raises(ArtifactIdTaken, match="another tenant"):
            store.promote_version("art-1", version)
        assert store.get_artifact("art-1", 2) is None
        assert store.promote_version("art-1", version, tenant="acme").version == 2

    def test_a_refused_promotion_closes_the_source_reader(self, store, monkeypatch):
        version = store.create_artifact("art-1", "prov-a", tenant="acme")
        store.blob_store.write_blob("art-1", version, b"theirs")
        store.finalize_artifact("art-1", version, "{}", 1, 6)
        readers = []
        open_reader = store.blob_store.open_blob_reader

        def tracked(artifact_id, version):
            reader = open_reader(artifact_id, version)
            readers.append(reader)
            return reader

        monkeypatch.setattr(store.blob_store, "open_blob_reader", tracked)

        with pytest.raises(ArtifactIdTaken):
            store.promote_version("art-1", version, tenant="globex")

        # On an object store the reader is a response body; left open it holds a connection.
        assert len(readers) == 1 and readers[0].closed

    def test_promotion_keeps_the_canonical_id_when_dedup_diverts(self, store):
        # Another artifact already holds this provenance in ready state, so
        # finalize_artifact would hand back *its* id and fail ours. Callers
        # resolve by id, so the promotion has to end with our id current.
        self._ready(store, "art-1", "prov-a", b"first")
        self._ready(store, "art-1", "prov-b", b"second")
        self._ready(store, "art-twin", "prov-a", b"first")

        promoted = store.promote_version("art-1", 1)

        assert promoted is not None
        assert promoted.id == "art-1"
        assert store.get_latest_version("art-1").provenance_hash == "prov-a"

    def test_promotion_keeps_its_own_bytes_when_another_id_holds_the_provenance(self, store):
        """A non-deterministic cell's twin holds other bytes; the reverted cell gets its own."""
        self._ready(store, "art-1", "prov-a", b"mine-bytes")
        self._ready(store, "art-1", "prov-b", b"second")
        twin = store.create_artifact("art-twin", "prov-a")
        store.write_blob("art-twin", twin, b"twin-bytes-differ")
        store.finalize_canonical_together([StagedVersion("art-twin", twin, "{}", 1, 17, "digest")])

        promoted = store.promote_version("art-1", 1)

        assert promoted is not None
        assert (promoted.id, promoted.state) == ("art-1", "ready")
        assert store.read_blob("art-1", promoted.version) == b"mine-bytes"
        assert promoted.byte_size == len(b"mine-bytes")
        assert store.read_blob("art-twin", twin) == b"twin-bytes-differ"


class TestRefreshSupersede:
    """Refresh rebuilds become new versions of the same artifact."""

    def test_finalize_supersedes_older_ready_version(self, store):
        """Finalizing v2 with v1's provenance demotes v1 to superseded."""
        store.create_artifact("art-1", "prov-x")
        store.write_blob("art-1", 1, b"bytes")
        store.finalize_artifact("art-1", 1, "{}", 10, 100)

        version = store.create_artifact("art-1", "prov-x")
        assert version == 2
        store.write_blob("art-1", 2, b"bytes")
        finalized = store.finalize_artifact("art-1", 2, "{}", 12, 120)

        assert finalized.version == 2
        assert finalized.state == "ready"
        assert store.get_artifact("art-1", 1).state == "superseded"

    def test_provenance_lookup_returns_rebuild(self, store):
        """After supersede, dedup lookups resolve the new version."""
        store.create_artifact("art-1", "prov-x")
        store.write_blob("art-1", 1, b"bytes")
        store.finalize_artifact("art-1", 1, "{}", 10, 100)
        store.create_artifact("art-1", "prov-x")
        store.write_blob("art-1", 2, b"bytes")
        store.finalize_artifact("art-1", 2, "{}", 12, 120)

        found = store.find_by_provenance("prov-x")
        assert found is not None
        assert (found.id, found.version) == ("art-1", 2)

    def test_different_id_dedup_supersedes_the_duplicate(self, store):
        """The cross-id duplicate race keeps one ready row; the loser is overtaken, not failed.

        It finished, so it keeps its metadata and stays readable by its own id and version,
        and usage counts no failure. Its own bytes go at once: it reads the canonical's, the
        store holds them once, and retention collects it without touching them.
        """
        store.create_artifact("art-1", "prov-x")
        store.write_blob("art-1", 1, _ipc_bytes(10))
        store.finalize_artifact("art-1", 1, "{}", 10, 100)

        store.create_artifact("art-2", "prov-x")
        store.write_blob("art-2", 1, _ipc_bytes(10))
        result = store.finalize_artifact("art-2", 1, "{}", 10, 100)

        assert (result.id, result.version) == ("art-1", 1)
        assert store.get_artifact("art-1", 1).state == "ready"
        overtaken = store.get_artifact("art-2", 1)
        assert overtaken.state == "superseded"
        assert (overtaken.row_count, overtaken.byte_size) == (10, 100)
        assert overtaken.content_sha256 == store.get_artifact("art-1", 1).content_sha256
        assert store.read_blob("art-2", 1) == _ipc_bytes(10)
        assert not store.blob_store.blob_exists("art-2", 1)
        assert store.get_usage()["failed_versions"] == 0
        assert store.get_usage()["total_bytes"] == 100
        assert store.garbage_collect(dry_run=True)["store_bytes"] == 100
        assert store.verify_artifacts() == []

        store.set_name("canonical", "art-1", 1)
        collected = store.garbage_collect(max_idle_days=0, collect_latest=True)
        assert collected["deleted_count"] == 1
        assert collected["deleted_bytes"] == 0
        assert store.get_artifact("art-2", 1) is None
        assert store.read_blob("art-1", 1) == _ipc_bytes(10)
        assert store.verify_artifacts() == []

    @pytest.mark.parametrize("hold", ["none", "alias", "current"])
    def test_deleting_a_canonical_hands_its_bytes_to_every_version_reading_them(self, store, hold):
        """An aliased pointer, or a cell's current value, keeps resolving after the delete,
        so it needs bytes of its own; a sweep never parts a pointer from its bytes either."""
        reader = "nb_x_cell_c_var_df" if hold == "current" else "art-2"
        store.create_artifact("art-1", "prov-x")
        store.write_blob("art-1", 1, _ipc_bytes(10))
        store.finalize_artifact("art-1", 1, "{}", 10, 100)
        store.create_artifact(reader, "prov-x", minted=hold != "current")
        store.write_blob(reader, 1, _ipc_bytes(10))
        store.finalize_artifact(reader, 1, "{}", 10, 100)
        if hold == "alias":
            store.set_alias("model", "champion", reader, 1)

        assert store.delete_artifact("art-1", 1)

        assert store.read_blob(reader, 1) == _ipc_bytes(10)
        assert store.blob_exists(reader, 1)
        assert store.verify_artifacts() == []
        if hold == "alias":
            assert store.resolve_alias("model", "champion").version == 1
        if hold == "current":
            assert store.get_latest_version(reader).version == 1

    def test_an_overtaken_version_whose_canonical_lost_its_blob_is_reported(self, store):
        """verify names the pointer's canonical rather than reporting an orphan blob."""
        store.create_artifact("art-1", "prov-x")
        store.write_blob("art-1", 1, _ipc_bytes(10))
        store.finalize_artifact("art-1", 1, "{}", 10, 100)
        store.create_artifact("art-2", "prov-x")
        store.write_blob("art-2", 1, _ipc_bytes(10))
        store.finalize_artifact("art-2", 1, "{}", 10, 100)

        store.blob_store.delete_blob("art-1", 1)

        assert store.read_blob("art-2", 1) is None
        findings = {f["artifact_id"]: f for f in store.verify_artifacts()}
        assert {k: f["problem"] for k, f in findings.items()} == {
            "art-1": "missing_blob",
            "art-2": "missing_blob",
        }
        assert "art-1@v=1" in findings["art-2"]["detail"]

    def test_a_retry_of_an_overtaken_finalize_returns_the_canonical(self, store):
        """A caller that lost the first call's response gets what it returned, not an error."""
        store.create_artifact("art-1", "prov-x")
        store.write_blob("art-1", 1, _ipc_bytes(10))
        store.finalize_artifact("art-1", 1, "{}", 10, 100)
        store.create_artifact("art-2", "prov-x")
        store.write_blob("art-2", 1, _ipc_bytes(10))
        first = store.finalize_artifact("art-2", 1, "{}", 10, 100)
        assert (first.id, first.version) == ("art-1", 1)

        again = store.finalize_and_set_name("art-2", 1, "{}", 10, 100, name="model")

        assert (again.id, again.version, again.state) == ("art-1", 1, "ready")
        assert store.get_artifact("art-2", 1).state == "superseded"
        resolved = store.resolve_name("model")
        assert (resolved.id, resolved.version) == ("art-1", 1)
        # A version a refresh of its own id superseded was finalized too: it comes back
        # as it is, readable (audit SL-5).
        store.create_artifact("art-3", "prov-y")
        store.write_blob("art-3", 1, _ipc_bytes(10))
        store.finalize_artifact("art-3", 1, "{}", 10, 100)
        store.create_artifact("art-3", "prov-y")
        store.write_blob("art-3", 2, _ipc_bytes(10))
        store.finalize_artifact("art-3", 2, "{}", 10, 100)
        retried = store.finalize_artifact("art-3", 1, "{}", 10, 100)
        assert (retried.id, retried.version, retried.state) == ("art-3", 1, "superseded")
        assert store.read_blob("art-3", 1) == _ipc_bytes(10)
        assert store.get_artifact("art-3", 2).state == "ready"
        # Only a failed version is refused.
        store.create_artifact("art-4", "prov-z")
        store.fail_artifact("art-4", 1)
        with pytest.raises(ValueError, match="not in building state"):
            store.finalize_artifact("art-4", 1, "{}", 10, 100)

    def test_the_integrity_branch_returns_the_winner(self, store, monkeypatch):
        """The unique index rejects a second ready row the lookup missed: the loser is
        superseded, reads the winner's bytes, and its own blob goes."""
        store.create_artifact("art-1", "prov-x")
        store.write_blob("art-1", 1, _ipc_bytes(10))
        store.finalize_artifact("art-1", 1, "{}", 10, 100)
        find = store.find_by_provenance
        calls = []

        def missing_once(*args, **kwargs):
            calls.append(True)
            return None if len(calls) == 1 else find(*args, **kwargs)

        monkeypatch.setattr(store, "find_by_provenance", missing_once)
        store.create_artifact("art-2", "prov-x")
        store.write_blob("art-2", 1, _ipc_bytes(10))

        result = store.finalize_artifact("art-2", 1, "{}", 10, 100)

        assert len(calls) == 2
        assert (result.id, result.version) == ("art-1", 1)
        assert store.get_artifact("art-2", 1).state == "superseded"
        assert store.read_blob("art-2", 1) == _ipc_bytes(10)
        assert not store.blob_store.blob_exists("art-2", 1)

    @pytest.mark.parametrize("hold", ["publish", "pin"])
    def test_deleting_a_canonical_hands_its_bytes_to_a_held_version_reading_them(self, store, hold):
        """A published or pinned version is a link somebody holds; the delete must not empty it."""
        store.create_artifact("art-1", "prov-x")
        store.write_blob("art-1", 1, _ipc_bytes(10))
        store.finalize_artifact("art-1", 1, "{}", 10, 100)
        store.create_artifact("art-2", "prov-x")
        store.write_blob("art-2", 1, _ipc_bytes(10))
        store.finalize_artifact("art-2", 1, "{}", 10, 100)
        if hold == "publish":
            store.publish_artifact("art-2", 1)
        else:
            store.retain("art-2", 1, kind="pin", holder="review")

        assert store.delete_artifact("art-1", 1)

        assert store.read_blob("art-2", 1) == _ipc_bytes(10)
        assert store.blob_exists("art-2", 1)
        assert store.verify_artifacts() == []

    @pytest.mark.parametrize("hold", ["publish", "pin"])
    def test_deleting_a_canonical_whose_blob_is_gone_under_a_held_reader_refuses(self, store, hold):
        """With no bytes to hand over, the delete would leave the held link empty: it stops."""
        store.create_artifact("art-1", "prov-x")
        store.write_blob("art-1", 1, _ipc_bytes(10))
        store.finalize_artifact("art-1", 1, "{}", 10, 100)
        store.create_artifact("art-2", "prov-x")
        store.write_blob("art-2", 1, _ipc_bytes(10))
        store.finalize_artifact("art-2", 1, "{}", 10, 100)
        if hold == "publish":
            store.publish_artifact("art-2", 1)
        else:
            store.retain("art-2", 1, kind="pin", holder="review")
        store.blob_store.delete_blob("art-1", 1)

        with pytest.raises(ValueError, match="whose blob is gone"):
            store.delete_artifact("art-1", 1)

        assert store.get_artifact("art-1", 1) is not None
        conn = store._get_connection()
        try:
            held = conn.execute(
                "SELECT state, superseded_by FROM artifact_versions WHERE id = ? AND version = 1",
                ("art-2",),
            ).fetchone()
        finally:
            conn.close()
        assert (held["state"], held["superseded_by"]) == ("superseded", "art-1@v=1")

    def test_finalize_and_set_name_on_a_duplicate_names_the_canonical(self, backend_store):
        """A new id with a ready provenance finalizes into the ready one, and the name follows."""
        _make_ready_artifact(backend_store, "art-1", "prov-x")
        backend_store.create_artifact("art-2", "prov-x")
        backend_store.write_blob("art-2", 1, _ipc_bytes(1))

        finalized = backend_store.finalize_and_set_name("art-2", 1, "{}", 1, 10, name="report")

        assert (finalized.id, finalized.version) == ("art-1", 1)
        assert backend_store.get_artifact("art-2", 1).state == "superseded"
        resolved = backend_store.resolve_name("report")
        assert (resolved.id, resolved.version) == ("art-1", 1)

    def test_finalize_and_set_name_supersedes(self, store):
        """The atomic finalize+name path supersedes the same way."""
        store.create_artifact("art-1", "prov-x")
        store.write_blob("art-1", 1, b"bytes")
        store.finalize_and_set_name("art-1", 1, "{}", 10, 100, name="model")
        store.create_artifact("art-1", "prov-x")
        store.write_blob("art-1", 2, b"bytes")
        finalized = store.finalize_and_set_name("art-1", 2, "{}", 12, 120, name="model")

        assert finalized.version == 2
        assert store.get_artifact("art-1", 1).state == "superseded"
        resolved = store.resolve_name("model")
        assert (resolved.id, resolved.version) == ("art-1", 2)


class TestZombieSweep:
    """Stale building artifacts are demoted to failed."""

    def test_old_building_demoted(self, store):
        store.create_artifact("zombie", "prov-z")
        swept = store.sweep_zombie_builds(max_age_seconds=0)
        assert swept == 1
        assert store.get_artifact("zombie", 1).state == "failed"

    def test_recent_building_kept(self, store):
        store.create_artifact("fresh", "prov-f")
        swept = store.sweep_zombie_builds(max_age_seconds=3600)
        assert swept == 0
        assert store.get_artifact("fresh", 1).state == "building"

    def test_ready_untouched(self, store):
        store.create_artifact("done", "prov-d")
        store.write_blob("done", 1, b"bytes")
        store.finalize_artifact("done", 1, "{}", 1, 10)
        swept = store.sweep_zombie_builds(max_age_seconds=0)
        assert swept == 0
        assert store.get_artifact("done", 1).state == "ready"

    def test_a_build_with_a_live_lease_keeps_its_rows(self, store):
        """A run outlasts the cutoff: its target, staged outputs and reports are its own."""
        builds = BuildStore(store.db_path, dialect=store.dialect)
        releases = ReleaseStore(store, builds)
        build_id, key = "b1", "computation-1"
        target = store.create_artifact("run", "prov-run", computation_key=key)
        builds.create_build(build_id, "run", target, executor_ref="x", computation_key=key)
        assert builds.open_attempt(
            build_id,
            "a1",
            writable_until=time.time() + 3600,
            lease_owner="me",
            lease_duration_seconds=600,
        )
        release = releases.prepare(build_id, "a1", "checkpoint")
        store.create_artifact("staged", "prov-staged", release_id=release.release_id)
        store.create_artifact("report", "prov-report", computation_key=key)
        store.create_artifact("stray", "prov-stray")

        assert store.sweep_zombie_builds(max_age_seconds=0) == 1
        assert {v.id for v in store.list_artifacts(state="building")} == {"run", "staged", "report"}

        assert builds.lapse_lease(build_id, "me")
        assert store.sweep_zombie_builds(max_age_seconds=0) == 3


class TestVerifyArtifacts:
    """Store-wide blob/metadata consistency check."""

    def _make_ready(self, store, artifact_id: str, provenance: str, rows: int) -> None:
        store.create_artifact(artifact_id, provenance)
        store.write_blob(artifact_id, 1, _ipc_bytes(rows))
        store.finalize_artifact(artifact_id, 1, "{}", rows, 100)

    def test_consistent_store_is_clean(self, store):
        self._make_ready(store, "good", "prov-g", 5)
        assert store.verify_artifacts() == []

    def test_row_count_mismatch_detected(self, store):
        store.create_artifact("short", "prov-s")
        store.write_blob("short", 1, _ipc_bytes(3))
        store.finalize_artifact("short", 1, "{}", 99, 100)  # lies about rows

        findings = store.verify_artifacts()
        assert len(findings) == 1
        assert findings[0]["problem"] == "row_count_mismatch"
        assert findings[0]["artifact_id"] == "short"

    def test_concatenated_streams_detected(self, store):
        """Concatenated IPC streams are flagged as invalid_stream."""
        store.create_artifact("concat", "prov-c")
        store.write_blob("concat", 1, _ipc_bytes(3) + _ipc_bytes(3))
        store.finalize_artifact("concat", 1, "{}", 6, 100)

        findings = store.verify_artifacts()
        assert len(findings) == 1
        assert findings[0]["problem"] == "invalid_stream"

    def test_missing_blob_detected(self, store):
        store.create_artifact("ghost", "prov-gh")
        store.write_blob("ghost", 1, b"bytes")
        store.finalize_artifact("ghost", 1, "{}", 1, 10)
        store.blob_store.delete_blob("ghost", 1)  # lost since

        findings = store.verify_artifacts()
        assert len(findings) == 1
        assert findings[0]["problem"] == "missing_blob"


class TestLegacyDefaultTenantNames:
    """Artifacts stamped with legacy '_default' stay nameable."""

    def test_tenantless_request_can_name_default_artifact(self, store):
        store.create_artifact("legacy", "prov-l", tenant="_default")
        store.write_blob("legacy", 1, b"bytes")
        store.finalize_artifact("legacy", 1, "{}", 1, 10)

        # Older PUT uploads stamped "_default" while the names routes resolve single-tenant
        # requests to None; that combination must not leave the artifact unnameable.
        store.set_name("legacy-name", "legacy", 1, tenant=None)  # must not raise
        resolved = store.resolve_name("legacy-name")
        assert (resolved.id, resolved.version) == ("legacy", 1)

    def test_real_tenant_mismatch_still_rejected(self, store):
        store.create_artifact("owned", "prov-o", tenant="acme")
        store.write_blob("owned", 1, b"bytes")
        store.finalize_artifact("owned", 1, "{}", 1, 10)

        # Answered as a missing artifact: the error must not confirm it exists, or name its tenant.
        with pytest.raises(ArtifactNotFoundError, match="not found") as excinfo:
            store.set_name("steal", "owned", 1, tenant="globex")
        assert "acme" not in str(excinfo.value)


def _idle_everything(store) -> None:
    """Every version last used long ago, so a sweep by age may take it."""
    conn = store._get_connection()
    try:
        conn.execute("UPDATE artifact_versions SET created_at = 0, last_used_at = 0")
        conn.commit()
    finally:
        conn.close()


def _make_ready_artifact(store, artifact_id: str, provenance: str) -> None:
    store.create_artifact(artifact_id, provenance)
    store.write_blob(artifact_id, 1, _ipc_bytes(1))
    store.finalize_artifact(artifact_id, 1, "{}", 1, 10)


class TestAliases:
    """Registry aliases: intent pointers on a name."""

    def test_set_and_resolve(self, store):
        _make_ready_artifact(store, "model-a", "prov-a")
        store.set_alias("demo/model", "champion", "model-a", 1)
        resolved = store.resolve_alias("demo/model", "champion")
        assert (resolved.id, resolved.version) == ("model-a", 1)

    def test_many_aliases_per_name(self, store):
        _make_ready_artifact(store, "model-a", "prov-a")
        _make_ready_artifact(store, "model-b", "prov-b")
        store.set_alias("demo/model", "champion", "model-a", 1)
        store.set_alias("demo/model", "candidate", "model-b", 1)

        aliases = store.list_aliases("demo/model")
        assert [(a.alias, a.artifact_id) for a in aliases] == [
            ("candidate", "model-b"),
            ("champion", "model-a"),
        ]

    def test_listing_every_alias_spans_tenants_in_name_and_alias_order(self, backend_store):
        for artifact_id, tenant, name, alias in (
            ("mine", None, "zeta", "champion"),
            ("theirs", "acme", "alpha", "champion"),
            ("ours", "acme", "alpha", "candidate"),
        ):
            version = _finished(backend_store, artifact_id, f"prov-{artifact_id}", tenant=tenant)
            backend_store.set_alias(name, alias, artifact_id, version, tenant=tenant)

        listed = backend_store.list_all_aliases()

        assert [(a.name, a.alias, a.artifact_id, a.tenant) for a in listed] == [
            ("alpha", "candidate", "ours", "acme"),
            ("alpha", "champion", "theirs", "acme"),
            ("zeta", "champion", "mine", None),
        ]
        assert [a.name for a in backend_store.list_aliases()] == ["zeta"]

    def test_alias_move_keeps_old_version_reachable(self, store):
        """Promotion must not lose the old champion."""
        _make_ready_artifact(store, "model-a", "prov-a")
        _make_ready_artifact(store, "model-b", "prov-b")
        store.set_alias("demo/model", "champion", "model-a", 1)
        store.set_alias("demo/model", "champion", "model-b", 1)  # promote

        # Champion moved...
        assert store.resolve_alias("demo/model", "champion").id == "model-b"
        # ...and the audit answers "what was champion before?"
        moves = [e for e in store.read_audit(name="demo/model") if e["action"] == "alias_set"]
        assert len(moves) == 2
        latest = moves[0]
        assert latest["artifact_id"] == "model-b"
        assert latest["from_version"] == 1  # pointed at model-a v1 before

    def test_unknown_artifact_rejected(self, store):
        with pytest.raises(ValueError, match="not found"):
            store.set_alias("demo/model", "champion", "ghost", 1)

    def test_superseded_artifact_allowed(self, store):
        _make_ready_artifact(store, "model-a", "prov-x")
        store.create_artifact("model-a", "prov-x")
        store.write_blob("model-a", 2, _ipc_bytes(1))
        store.finalize_artifact("model-a", 2, "{}", 1, 10)  # supersedes v1

        # An alias may pin the superseded version (still immutable + readable)
        store.set_alias("demo/model", "baseline", "model-a", 1)
        assert store.resolve_alias("demo/model", "baseline").version == 1

    def test_delete_alias(self, store):
        _make_ready_artifact(store, "model-a", "prov-a")
        store.set_alias("demo/model", "champion", "model-a", 1)
        assert store.delete_alias("demo/model", "champion") is True
        assert store.resolve_alias("demo/model", "champion") is None
        assert store.delete_alias("demo/model", "champion") is False


class TestTags:
    """Version tags: facts about one artifact build."""

    def test_set_get_tags(self, store):
        _make_ready_artifact(store, "model-a", "prov-a")
        store.set_tag("model-a", 1, "auc", "0.91")
        store.set_tag("model-a", 1, "validated_by", "fangchen")
        assert store.get_tags("model-a", 1) == {"auc": "0.91", "validated_by": "fangchen"}

    def test_tag_overwrite(self, store):
        _make_ready_artifact(store, "model-a", "prov-a")
        store.set_tag("model-a", 1, "auc", "0.91")
        store.set_tag("model-a", 1, "auc", "0.93")
        assert store.get_tags("model-a", 1) == {"auc": "0.93"}

    def test_tag_unknown_artifact_rejected(self, store):
        with pytest.raises(ValueError, match="not found"):
            store.set_tag("ghost", 1, "k", "v")

    def test_delete_tag(self, store):
        _make_ready_artifact(store, "model-a", "prov-a")
        store.set_tag("model-a", 1, "auc", "0.91")
        assert store.delete_tag("model-a", 1, "auc") is True
        assert store.get_tags("model-a", 1) == {}


class TestRegistryAudit:
    """Append-only audit of name/alias/tag mutations."""

    def test_name_moves_audited_with_history(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        _make_ready_artifact(store, "m2", "prov-2")
        store.set_name("demo/model", "m1", 1)
        store.set_name("demo/model", "m2", 1)  # the silent swap, recorded

        entries = store.read_audit(name="demo/model")
        assert [e["action"] for e in entries] == ["name_set", "name_set"]
        assert entries[0]["artifact_id"] == "m2"
        assert entries[0]["from_version"] == 1
        assert entries[1]["from_version"] is None  # first set had no previous

    def test_name_delete_audited(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        store.set_name("demo/model", "m1", 1)
        store.delete_name("demo/model")
        actions = [e["action"] for e in store.read_audit(name="demo/model")]
        assert actions[0] == "name_delete"

    def test_a_deleted_version_s_names_and_aliases_are_audited_from_it(self, backend_store):
        store = backend_store
        _make_ready_artifact(store, "m1", "prov-1")
        store.set_name("demo/model", "m1", 1, tenant="acme")
        store.set_alias("demo/model", "champion", "m1", 1, tenant="acme")

        assert store.delete_artifact("m1", 1)

        assert [
            (e["action"], e["alias"], e["from_artifact_id"], e["from_version"], e["tenant"])
            for e in store.read_audit(name="demo/model", tenant="acme")[:2]
        ] == [
            ("alias_delete", "champion", "m1", 1, "acme"),
            ("name_delete", None, "m1", 1, "acme"),
        ]
        assert {e["action"] for e in store.read_audit(artifact_id="m1")} >= {
            "alias_delete",
            "name_delete",
        }

    def test_finalize_promotion_audited(self, store):
        """Names set through finalize_and_set_name land in the audit too."""
        store.create_artifact("m1", "prov-f")
        store.write_blob("m1", 1, _ipc_bytes(1))
        store.finalize_and_set_name("m1", 1, "{}", 1, 10, name="auto/model")
        entries = store.read_audit(name="auto/model")
        assert entries and entries[0]["action"] == "name_set"

    def test_tag_audit_carries_key_value(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        store.set_tag("m1", 1, "auc", "0.91", actor="ci-bot")
        entry = store.read_audit(artifact_id="m1")[0]
        assert entry["action"] == "tag_set"
        assert (entry["key"], entry["value"]) == ("auc", "0.91")
        assert entry["actor"] == "ci-bot"

    def test_audit_filters_and_limit(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        for i in range(5):
            store.set_tag("m1", 1, f"k{i}", "v")
        assert len(store.read_audit(artifact_id="m1", limit=3)) == 3
        assert store.read_audit(name="unrelated") == []


class TestPendingAliasChanges:
    """Approval-gate mechanics: request, approve, reject."""

    def test_request_and_approve_set(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        store.request_alias_change(
            "demo/model", "champion", "set", artifact_id="m1", version=1, actor="requester"
        )

        # Not applied yet
        assert store.resolve_alias("demo/model", "champion") is None
        pending = store.list_pending_changes()
        assert len(pending) == 1 and pending[0]["action"] == "set"

        applied = store.approve_alias_change("demo/model", "champion", actor="approver")
        assert applied["artifact_id"] == "m1"
        assert store.resolve_alias("demo/model", "champion").id == "m1"
        assert store.list_pending_changes() == []

        # Audit trail: request -> approved -> the applied alias_set
        actions = [e["action"] for e in store.read_audit(name="demo/model")]
        assert actions[:3] == ["alias_set", "alias_approved", "alias_request_set"]
        approved = next(
            e for e in store.read_audit(name="demo/model") if e["action"] == "alias_approved"
        )
        assert approved["actor"] == "approver"

    @pytest.mark.parametrize(
        ("replacement", "message"),
        [
            (("set", "m2", 1, "alice"), "alice now asks for m2@v=1"),
            (("set", "m1", 1, "carol"), "carol now asks for m1@v=1"),
            (("delete", None, None, "alice"), "alice now asks for a delete"),
            (("set", "m1", 1, None), "a request now asks for m1@v=1"),
            (("set", "m1", 1, "alice"), "alice now asks for m1@v=1"),  # asked again
        ],
    )
    def test_an_approval_applies_only_the_change_its_approver_reviewed(
        self, store, monkeypatch, replacement, message
    ):
        for artifact_id in ("m1", "m2", "m3"):
            _make_ready_artifact(store, artifact_id, f"prov-{artifact_id}")
        store.set_alias("demo/model", "champion", "m3", 1)
        # A clock that always moves on, so a request asked again is stamped anew.
        ticks = [1000.0]
        monkeypatch.setattr(time, "time", lambda: ticks.append(ticks[-1] + 1) or ticks[-1])
        store.request_alias_change("demo/model", "champion", "set", "m1", 1, actor="alice")
        (seen,) = store.list_pending_changes()
        # Replaced after the approver read it and before they approve.
        action, artifact_id, version, actor = replacement
        store.request_alias_change(
            "demo/model", "champion", action, artifact_id, version, actor=actor
        )
        monkeypatch.undo()

        with pytest.raises(ValueError, match=f"no longer the one reviewed: {message}"):
            store.approve_alias_change("demo/model", "champion", actor="bob", reviewed=seen)
        with pytest.raises(ValueError, match="no longer the one reviewed"):
            store.reject_alias_change("demo/model", "champion", actor="bob", reviewed=seen)

        assert store.resolve_alias("demo/model", "champion").id == "m3"
        (pending,) = store.list_pending_changes()
        assert (
            store.approve_alias_change("demo/model", "champion", actor="bob", reviewed=pending)[
                "requested_by"
            ]
            == actor
        )

    def test_a_review_of_one_alias_approves_no_other(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        for alias in ("staging", "champion"):
            store.request_alias_change("demo/model", alias, "set", "m1", 1, actor="alice")
        staging = next(c for c in store.list_pending_changes() if c["alias"] == "staging")

        with pytest.raises(ValueError, match="no longer the one reviewed"):
            store.approve_alias_change("demo/model", "champion", actor="bob", reviewed=staging)
        assert store.approve_alias_change("demo/model", "staging", actor="bob", reviewed=staging)

    def test_reject_discards(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        store.request_alias_change("demo/model", "champion", "set", artifact_id="m1", version=1)
        rejected = store.reject_alias_change("demo/model", "champion", actor="reviewer")
        assert rejected["artifact_id"] == "m1"
        assert store.resolve_alias("demo/model", "champion") is None
        assert store.list_pending_changes() == []
        actions = [e["action"] for e in store.read_audit(name="demo/model")]
        assert actions[0] == "alias_rejected"

    def test_request_delete_then_approve(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        store.set_alias("demo/model", "champion", "m1", 1)
        store.request_alias_change("demo/model", "champion", "delete")
        # still resolvable until approved
        assert store.resolve_alias("demo/model", "champion") is not None
        store.approve_alias_change("demo/model", "champion")
        assert store.resolve_alias("demo/model", "champion") is None

    def test_new_request_replaces_previous(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        _make_ready_artifact(store, "m2", "prov-2")
        store.request_alias_change("demo/model", "champion", "set", artifact_id="m1", version=1)
        store.request_alias_change("demo/model", "champion", "set", artifact_id="m2", version=1)
        pending = store.list_pending_changes()
        assert len(pending) == 1
        assert pending[0]["artifact_id"] == "m2"

    def test_approve_without_pending_raises(self, store):
        with pytest.raises(ValueError, match="No pending change"):
            store.approve_alias_change("demo/model", "champion")

    def test_request_set_validates_artifact(self, store):
        with pytest.raises(ValueError, match="not found"):
            store.request_alias_change(
                "demo/model", "champion", "set", artifact_id="ghost", version=1
            )


class TestAliasedArtifactProtection:
    """GC and delete respect alias pointers."""

    def test_gc_spares_aliased_artifact(self, store):
        _make_ready_artifact(store, "pinned", "prov-p")
        store.set_alias("demo/model", "champion", "pinned", 1)

        result = store.garbage_collect(max_idle_days=0)
        assert store.get_artifact("pinned", 1) is not None, result
        assert store.resolve_alias("demo/model", "champion") is not None

    def test_gc_spares_aliased_superseded_version(self, store):
        """An alias pinning a superseded version keeps it from GC."""
        _make_ready_artifact(store, "model", "prov-s")
        store.create_artifact("model", "prov-s")
        store.write_blob("model", 2, _ipc_bytes(1))
        store.finalize_artifact("model", 2, "{}", 1, 10)  # supersedes v1
        store.set_alias("demo/model", "champion", "model", 1)
        store.set_name("demo/model", "model", 2)  # name guards v2

        store.garbage_collect(max_idle_days=0)

        champion = store.resolve_alias("demo/model", "champion")
        assert champion is not None and champion.version == 1

    def test_gc_still_collects_unreferenced(self, store):
        """A lone unnamed artifact is a current value; reclaiming it takes the explicit opt-in."""
        _make_ready_artifact(store, "loose", "prov-l")
        result = store.garbage_collect(max_idle_days=0, collect_latest=True)
        assert result["deleted_count"] == 1
        assert store.get_artifact("loose", 1) is None

    def test_delete_artifact_cleans_aliases_and_tags(self, store):
        _make_ready_artifact(store, "doomed", "prov-d")
        store.set_alias("demo/model", "candidate", "doomed", 1)
        store.set_tag("doomed", 1, "auc", "0.5")

        assert store.delete_artifact("doomed", 1) is True
        assert store.resolve_alias("demo/model", "candidate") is None
        assert store.get_tags("doomed", 1) == {}
        # The forced alias removal is auditable
        entries = store.read_audit(name="demo/model")
        assert entries[0]["action"] == "alias_delete"


class TestApproveAtomicity:
    """approve_alias_change is one transaction."""

    def test_dead_target_keeps_pending_intact(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        store.request_alias_change("demo/model", "champion", "set", artifact_id="m1", version=1)
        # The target dies between request and approve: not by delete_artifact, which
        # refuses a pending change's target, but as a row lost some other way.
        conn = store._get_connection()
        conn.execute("DELETE FROM artifact_versions WHERE id = 'm1' AND version = 1")
        conn.commit()
        conn.close()

        with pytest.raises(ValueError, match="no longer available"):
            store.approve_alias_change("demo/model", "champion")

        # The pending entry survives for an explicit reject
        assert len(store.list_pending_changes()) == 1
        # And no phantom approval landed in the audit
        actions = [e["action"] for e in store.read_audit(name="demo/model")]
        assert "alias_approved" not in actions

    def test_approve_applies_and_audits_in_order(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        store.request_alias_change(
            "demo/model", "champion", "set", artifact_id="m1", version=1, actor="req"
        )
        store.approve_alias_change("demo/model", "champion", actor="approver")

        assert store.resolve_alias("demo/model", "champion").id == "m1"
        entries = store.read_audit(name="demo/model")
        assert [e["action"] for e in entries] == [
            "alias_set",
            "alias_approved",
            "alias_request_set",
        ]
        assert entries[0]["actor"] == "approver"


def _no_wait_store(store: ArtifactStore) -> ArtifactStore:
    """A second store on the same database, as another process opens one, that never waits."""
    dialect = store.dialect
    if dialect.name == "sqlite":
        other: SqlDialect = SqliteDialect(store.db_path)
        no_wait = "PRAGMA busy_timeout = 0"
    else:
        other = type(dialect)(dialect.dsn)  # type: ignore[attr-defined]
        no_wait = "SET lock_timeout = '1ms'"
    competitor = ArtifactStore(store.artifact_dir, dialect=other)
    connect = competitor._get_connection

    def connect_without_waiting():
        conn = connect()
        conn.execute(no_wait)
        return conn

    competitor._get_connection = connect_without_waiting
    return competitor


def race_after_pending_read(store, competitor, first, second) -> tuple[object, object]:
    """Run ``first(store)``, landing ``second(competitor)`` right after it reads the pending row.

    ``competitor`` is a second store whose connections do not wait for a lock. One that finds it
    held runs ``second`` again once ``first`` is done, as a second process waiting on it would.
    Returns each call's result, or the ``ValueError`` it raised.
    """
    outcomes: dict[str, object] = {}
    state = {"read": False, "locked": False}

    def call(key, fn, target):
        try:
            outcomes[key] = fn(target)
        except ValueError as exc:
            outcomes[key] = exc

    class Interleaved:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, attr):
            return getattr(self._inner, attr)

        def execute(self, sql, params=()):
            if state["read"] and not state["locked"] and "second" not in outcomes:
                try:
                    call("second", second, competitor)
                except competitor.dialect.operational_error:
                    state["locked"] = True
            cursor = self._inner.execute(sql, params)
            if "FROM registry_pending" in sql:
                state["read"] = True
            return cursor

    connect = store._get_connection
    store._get_connection = lambda: Interleaved(connect())
    try:
        call("first", first, store)
    finally:
        store._get_connection = connect
    if state["locked"]:
        call("second", second, competitor)
    return outcomes["first"], outcomes["second"]


_DECISIONS = {
    "approve": lambda s: s.approve_alias_change("demo/model", "champion"),
    "reject": lambda s: s.reject_alias_change("demo/model", "champion"),
}


class TestPendingChangeRaces:
    """Reading a pending change and consuming it is one step, across connections and nodes."""

    @pytest.fixture
    def store(self, backend_store):
        return backend_store

    @pytest.fixture
    def competitor(self, store):
        competitor = _no_wait_store(store)
        yield competitor
        competitor.dialect.close()

    @pytest.mark.parametrize(("first", "second"), [("approve", "reject"), ("reject", "approve")])
    def test_an_approve_and_a_reject_of_one_change_have_one_winner(
        self, store, competitor, first, second
    ):
        _make_ready_artifact(store, "m1", "prov-1")
        store.request_alias_change("demo/model", "champion", "set", artifact_id="m1", version=1)

        won, lost = race_after_pending_read(
            store, competitor, _DECISIONS[first], _DECISIONS[second]
        )

        assert won["artifact_id"] == "m1"
        assert isinstance(lost, ValueError) and "No pending change" in str(lost)
        actions = [e["action"] for e in store.read_audit(name="demo/model")]
        assert ("alias_approved" in actions, "alias_rejected" in actions) == (
            first == "approve",
            first == "reject",
        )
        assert (store.resolve_alias("demo/model", "champion") is not None) == (first == "approve")

    def test_an_approval_leaves_a_newer_request_pending(self, store, competitor):
        _make_ready_artifact(store, "m1", "prov-1")
        _make_ready_artifact(store, "m2", "prov-2")
        store.request_alias_change("demo/model", "champion", "set", artifact_id="m1", version=1)

        applied, requested = race_after_pending_read(
            store,
            competitor,
            _DECISIONS["approve"],
            lambda s: s.request_alias_change(
                "demo/model", "champion", "set", artifact_id="m2", version=1
            ),
        )

        assert applied["artifact_id"] == "m1" and requested is True
        assert store.resolve_alias("demo/model", "champion").id == "m1"
        audit = store.read_audit(name="demo/model")
        assert [e["artifact_id"] for e in audit if e["action"] == "alias_approved"] == ["m1"]
        assert [p["artifact_id"] for p in store.list_pending_changes()] == ["m2"]


class TestCreateArtifactVersionRace:
    """Concurrent creates for one artifact id allocate distinct versions."""

    def test_threaded_creates_never_collide(self, store):
        _make_ready_artifact(store, "contended", "prov-base")
        errors: list[Exception] = []
        versions: list[int] = []
        barrier = threading.Barrier(4)

        def create(n):
            try:
                barrier.wait()
                versions.append(store.create_artifact("contended", f"prov-{n}"))
            except Exception as e:  # noqa: BLE001 (collecting for assertion)
                errors.append(e)

        threads = [threading.Thread(target=create, args=(i,)) for i in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert errors == []
        assert sorted(versions) == [2, 3, 4, 5]


class TestAliasIdempotence:
    """Identical-target alias writes are no-ops."""

    def test_set_alias_same_target_is_noop(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        assert store.set_alias("demo/model", "champion", "m1", 1) is True
        before = len(store.read_audit(name="demo/model"))
        assert store.set_alias("demo/model", "champion", "m1", 1) is False
        assert len(store.read_audit(name="demo/model")) == before  # no audit spam

    def test_request_for_live_pointer_is_noop(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        store.set_alias("demo/model", "champion", "m1", 1)
        assert (
            store.request_alias_change("demo/model", "champion", "set", artifact_id="m1", version=1)
            is False
        )
        assert store.list_pending_changes() == []

    def test_request_for_new_target_still_queues(self, store):
        _make_ready_artifact(store, "m1", "prov-1")
        _make_ready_artifact(store, "m2", "prov-2")
        store.set_alias("demo/model", "champion", "m1", 1)
        assert (
            store.request_alias_change("demo/model", "champion", "set", artifact_id="m2", version=1)
            is True
        )
        assert len(store.list_pending_changes()) == 1


class _PausedAfterRead:
    """A connection that, once it has read *table*, gives another writer a moment."""

    def __init__(self, conn, table: str, read: threading.Event, other_done: threading.Event):
        self._conn, self._table, self._read, self._other_done = conn, table, read, other_done

    def execute(self, sql, *args, **kwargs):
        cursor = self._conn.execute(sql, *args, **kwargs)
        if not self._read.is_set() and sql.lstrip().startswith("SELECT") and self._table in sql:
            self._read.set()
            # Long enough for an unserialized writer to commit; one that waits for this
            # transaction does not finish, so the wait times out.
            self._other_done.wait(1)
        return cursor

    def __getattr__(self, name):
        return getattr(self._conn, name)


def _moves(store, name: str, alias: str | None) -> list[tuple[str, int | None, int | None]]:
    events = sorted(store.read_audit(name=name), key=lambda event: event["seq"])
    return [
        (event["action"], event["from_version"], event["to_version"])
        for event in events
        if event["alias"] == alias and event["action"] != "alias_approved"
    ]


class TestAuditedMovesFromWhatWasThere:
    """A pointer's audited move or deletion names the target it replaced, though another
    writer moves it meanwhile."""

    @pytest.mark.parametrize(
        ("alias", "slow", "expected"),
        [
            (None, "set", [("set", None, 1), ("set", 1, 2), ("set", 2, 3)]),
            (None, "finalize", [("set", None, 1), ("set", 1, 2), ("set", 2, 3)]),
            (None, "delete", [("set", None, 1), ("delete", 1, None), ("set", None, 3)]),
            ("prod", "set", [("set", None, 1), ("set", 1, 2), ("set", 2, 3)]),
            ("prod", "delete", [("set", None, 1), ("delete", 1, None), ("set", None, 3)]),
        ],
    )
    def test_a_move_racing_another_is_audited_from_its_predecessor(
        self, backend_store, monkeypatch, alias, slow, expected
    ):
        store = backend_store
        if slow == "set" and store.dialect.name == "sqlite":
            pytest.skip("a move locks its target, which on SQLite is the write lock")
        for version in (1, 2, 3):
            store.create_artifact("x", f"prov-{version}")
            store.write_blob("x", version, _ipc_bytes(version))
            store.finalize_artifact("x", version, "{}", 1, 10)

        def point(version: int) -> None:
            if alias is None:
                store.set_name("m", "x", version)
            else:
                store.set_alias("m", alias, "x", version)

        def drop() -> None:
            if alias is None:
                store.delete_name("m")
            else:
                store.delete_alias("m", alias)

        writes = {
            "set": lambda: point(2),
            # A retry of x@2's finalize, which names its result again.
            "finalize": lambda: store.finalize_and_set_name("x", 2, "{}", 1, 10, "m"),
            "delete": drop,
        }
        point(1)
        read, other_done = threading.Event(), threading.Event()
        table = "artifact_names" if alias is None else "artifact_aliases"
        connect = store._get_connection
        writer = threading.Thread(target=writes[slow])
        monkeypatch.setattr(
            store,
            "_get_connection",
            lambda: (
                _PausedAfterRead(connect(), table, read, other_done)
                if threading.current_thread() is writer
                else connect()
            ),
        )
        writer.start()
        assert read.wait(10)
        point(3)
        other_done.set()
        writer.join(10)
        assert not writer.is_alive()

        kind = "name" if alias is None else "alias"
        assert _moves(store, "m", alias) == [
            (f"{kind}_{action}", before, after) for action, before, after in expected
        ]

    def test_a_request_racing_a_move_is_audited_before_it(self, backend_store, monkeypatch):
        store = backend_store
        if store.dialect.name == "sqlite":
            pytest.skip("a request locks its target, which on SQLite is the write lock")
        for version in (1, 2):
            store.create_artifact("x", f"prov-{version}")
            store.write_blob("x", version, _ipc_bytes(version))
            store.finalize_artifact("x", version, "{}", 1, 10)
        store.set_alias("m", "prod", "x", 1)
        read, other_done, moving = threading.Event(), threading.Event(), threading.Event()
        connect = store._get_connection
        requested = {}
        requester = threading.Thread(
            target=lambda: requested.update(
                queued=store.request_alias_change("m", "prod", "set", "x", 2)
            )
        )
        mover = threading.Thread(target=lambda: store.set_alias("m", "prod", "x", 2))

        def connection():
            if threading.current_thread() is requester:
                return _PausedAfterRead(connect(), "artifact_aliases", read, other_done)
            if threading.current_thread() is mover:
                moving.set()
            return connect()

        monkeypatch.setattr(store, "_get_connection", connection)
        requester.start()
        try:
            assert read.wait(10)
            mover.start()
            assert moving.wait(10)
            # Time for a mover that does not wait for the request to commit.
            mover.join(1)
        finally:
            other_done.set()
            requester.join(10)
            if mover.ident is not None:  # started
                mover.join(10)
        assert not requester.is_alive() and not mover.is_alive()

        # Queued because the alias was on x@1, so its audit row comes before the move.
        assert requested == {"queued": True}
        assert [
            (event["action"], event["to_version"])
            for event in sorted(store.read_audit(name="m"), key=lambda event: event["seq"])
        ] == [("alias_set", 1), ("alias_request_set", 2), ("alias_set", 2)]

    @pytest.mark.parametrize("alias", [None, "prod"])
    def test_a_deletion_is_audited_from_the_id_and_version_it_removed(self, store, alias):
        _make_ready_artifact(store, "y", "prov-y")
        if alias is None:
            store.set_name("m", "y", 1)
            store.delete_name("m")
        else:
            store.set_alias("m", alias, "y", 1)
            store.delete_alias("m", alias)

        deletion = store.read_audit(name="m")[0]
        assert (deletion["from_artifact_id"], deletion["from_version"]) == ("y", 1)


class TestAuditTenantScoping:
    """read_audit isolates by tenant for request-serving callers."""

    def _seed(self, store, tenant, name):
        store.create_artifact(f"{tenant}-a", f"prov-{tenant}", tenant=tenant)
        store.write_blob(f"{tenant}-a", 1, _ipc_bytes(1))
        store.finalize_artifact(f"{tenant}-a", 1, "{}", 1, 10)
        store.set_name(name, f"{tenant}-a", 1, tenant=tenant)

    def test_tenant_filter_isolates_history(self, store):
        self._seed(store, "acme", "acme/model")
        self._seed(store, "globex", "globex/model")

        acme = store.read_audit(tenant="acme")
        assert acme, "expected acme audit rows"
        assert all(e["tenant"] == "acme" for e in acme)
        assert not any(e["name"] == "globex/model" for e in acme)

        globex = store.read_audit(tenant="globex")
        assert all(e["tenant"] == "globex" for e in globex)

    def test_default_sentinel_returns_all_tenants(self, store):
        """No tenant arg gives the whole-store view (CLI / admin)."""
        self._seed(store, "acme", "acme/model")
        self._seed(store, "globex", "globex/model")
        tenants = {e["tenant"] for e in store.read_audit()}
        assert {"acme", "globex"} <= tenants

    def test_all_tenants_passed_is_the_default(self, store):
        """A caller can name the whole-store view, as a CLI flag passes it through."""
        self._seed(store, "acme", "acme/model")
        self._seed(store, "globex", "globex/model")
        assert store.read_audit(tenant=ALL_TENANTS) == store.read_audit()
        assert store.read_events(tenant=ALL_TENANTS) == store.read_events()
        assert {e["tenant"] for e in store.read_events(tenant=ALL_TENANTS)} >= {"acme", "globex"}

    def test_none_tenant_filters_to_default(self, store):
        """Explicit tenant=None scopes to the '' default tenant, not all."""
        _make_ready_artifact(store, "m1", "prov-1")  # tenant None -> ''
        store.set_name("default/model", "m1", 1)
        self._seed(store, "acme", "acme/model")

        default_rows = store.read_audit(tenant=None)
        assert default_rows
        assert all(e["tenant"] in (None, "") for e in default_rows)
        assert not any(e["name"] == "acme/model" for e in default_rows)


class TestApproveSeparationOfDuty:
    """approve_alias_change can forbid self-approval."""

    def _pending(self, store, requester):
        _make_ready_artifact(store, "m1", "prov-1")
        store.request_alias_change(
            "demo/model", "champion", "set", artifact_id="m1", version=1, actor=requester
        )

    def test_self_approve_blocked_when_required(self, store):
        self._pending(store, "alice")
        with pytest.raises(ValueError, match="Separation of duty"):
            store.approve_alias_change(
                "demo/model", "champion", actor="alice", require_distinct_approver=True
            )
        # Pending survives the rejected self-approval
        assert len(store.list_pending_changes()) == 1
        assert store.resolve_alias("demo/model", "champion") is None

    def test_distinct_approver_allowed(self, store):
        self._pending(store, "alice")
        store.approve_alias_change(
            "demo/model", "champion", actor="bob", require_distinct_approver=True
        )
        assert store.resolve_alias("demo/model", "champion").id == "m1"

    def test_self_approve_allowed_when_not_required(self, store):
        """Break-glass / personal mode: separation of duty off."""
        self._pending(store, "alice")
        store.approve_alias_change(
            "demo/model", "champion", actor="alice", require_distinct_approver=False
        )
        assert store.resolve_alias("demo/model", "champion").id == "m1"


class TestTagAndNameLookups:
    """Reverse lookups for the per-cell published-artifacts route: artifacts a cell published
    (``nb_cell`` tag) and the names pointing at a version.
    """

    def test_list_artifacts_by_tag(self, store):
        for aid, h in (("a1", "h1"), ("a2", "h2"), ("a3", "h3")):
            store.create_artifact(aid, h)
            store.write_blob(aid, 1, b"bytes")
            store.finalize_artifact(aid, 1, "{}", 0, 0)
        store.set_tag("a1", 1, "nb_cell", "cellX")
        store.set_tag("a3", 1, "nb_cell", "cellX")
        store.set_tag("a2", 1, "nb_cell", "cellY")

        assert store.list_artifacts_by_tag("nb_cell", "cellX") == [("a1", 1), ("a3", 1)]
        assert store.list_artifacts_by_tag("nb_cell", "cellY") == [("a2", 1)]
        assert store.list_artifacts_by_tag("nb_cell", "absent") == []


class TestListArtifactsSortAndSince:
    """The since / sort / order filters behind the artifacts dashboard."""

    @staticmethod
    def _add(store, aid, byte_size):
        store.create_artifact(aid, f"{aid}-hash")
        store.write_blob(aid, 1, b"bytes")
        store.finalize_artifact(aid, 1, "{}", 0, byte_size)

    def test_sort_by_byte_size(self, store):
        self._add(store, "small", 100)
        self._add(store, "big", 300)
        self._add(store, "mid", 200)
        asc = [a.id for a in store.list_artifacts(sort="byte_size", order="asc")]
        assert asc == ["small", "mid", "big"]
        desc = [a.id for a in store.list_artifacts(sort="byte_size", order="desc")]
        assert desc == ["big", "mid", "small"]

    def test_unknown_sort_falls_back_safely(self, store):
        # A non-whitelisted sort (or an injection attempt) falls back to
        # created_at rather than reaching the SQL.
        self._add(store, "a", 1)
        result = store.list_artifacts(sort="; DROP TABLE artifact_versions;--")
        assert [a.id for a in result] == ["a"]

    def test_since_filter(self, store):
        self._add(store, "a", 1)
        assert len(store.list_artifacts(since=0)) == 1
        assert store.list_artifacts(since=time.time() + 3600) == []

    def test_names_for_artifact(self, store):
        store.create_artifact("a1", "h1")
        store.write_blob("a1", 1, b"bytes")
        store.finalize_artifact("a1", 1, "{}", 0, 0)
        store.set_name("team/model", "a1", 1)

        assert store.names_for_artifact("a1", 1) == ["team/model"]
        assert store.names_for_artifact("a1", 2) == []
        assert store.names_for_artifact("nope", 1) == []


def _as_legacy_nullable_tenant_table(conn) -> None:
    """Rebuild ``artifact_versions`` in the pre-tenant shape: a nullable ``tenant`` and no
    uniqueness index, as stores written before tenants were normalized have, and stamped
    as they were, before any migration."""
    conn.executescript(
        """
        DROP INDEX IF EXISTS idx_tenant_provenance_unique;
        ALTER TABLE artifact_versions RENAME TO _av_old;
        CREATE TABLE artifact_versions (
            id TEXT NOT NULL, version INTEGER NOT NULL,
            state TEXT NOT NULL DEFAULT 'building', provenance_hash TEXT NOT NULL,
            schema_json TEXT, row_count INTEGER, byte_size INTEGER,
            created_at REAL NOT NULL, transform_spec TEXT, input_versions TEXT,
            tenant TEXT, principal TEXT, PRIMARY KEY (id, version)
        );
        -- Columns named, not ``SELECT *``: this table is deliberately the
        -- legacy shape, so every column added to the current schema would
        -- otherwise break the copy and this test would fail on each new
        -- migration for a reason that has nothing to do with tenants.
        INSERT INTO artifact_versions
            (id, version, state, provenance_hash, schema_json, row_count,
             byte_size, created_at, transform_spec, input_versions,
             tenant, principal)
        SELECT id, version, state, provenance_hash, schema_json, row_count,
               byte_size, created_at, transform_spec, input_versions,
               tenant, principal
        FROM _av_old;
        DROP TABLE _av_old;
        DELETE FROM schema_version;
        """
    )


class TestTenantNormalization:
    """Tenant is stored as '' (never NULL) for tenantless rows, and the isolation and uniqueness
    guarantees that depend on it.
    """

    def test_tenantless_provenance_uniqueness_enforced(self, store):
        """Two tenantless artifacts with one provenance cannot both be ready; NULL would be
        distinct.
        """
        store.create_artifact("art-1", "dup-prov")
        store.write_blob("art-1", 1, b"bytes")
        store.finalize_artifact("art-1", 1, "{}", 1, 10)
        store.create_artifact("art-2", "dup-prov")
        result = store.finalize_artifact("art-2", 1, "{}", 1, 10)
        assert result.id == "art-1"  # deduped to the first

        conn = sqlite3.connect(str(store.db_path))
        ready = conn.execute(
            "SELECT COUNT(*) FROM artifact_versions "
            "WHERE provenance_hash = 'dup-prov' AND state = 'ready'"
        ).fetchone()[0]
        conn.close()
        assert ready == 1

    def test_tenantless_finalize_does_not_dedup_cross_tenant(self, store):
        """A tenantless finalize must not dedup against a tenant's artifact and name it."""
        store.create_artifact("team-art", "shared-prov", tenant="team-a")
        store.write_blob("team-art", 1, b"bytes")
        store.finalize_artifact("team-art", 1, "{}", 1, 10)

        store.create_artifact("none-art", "shared-prov")  # tenantless
        store.write_blob("none-art", 1, b"bytes")
        result = store.finalize_and_set_name(
            "none-art", 1, "{}", 1, 10, name="my-name", tenant=None
        )
        # It finalizes as its own tenantless artifact, NOT team-a's.
        assert result.id == "none-art"
        resolved = store.resolve_name("my-name")
        assert resolved.id == "none-art"

    @staticmethod
    def _staged_over_a_ready_equal(store, provenance):
        """``canonical`` staged with the provenance ``equiv`` already holds ready, in team-a."""
        store.create_artifact("equiv", provenance, tenant="team-a")
        store.write_blob("equiv", 1, b"x" * 10)
        store.finalize_artifact("equiv", 1, "{}", 1, 10)
        store.create_artifact("canonical", provenance, tenant="team-a")
        store.write_blob("canonical", 1, b"x" * 10)
        return StagedVersion("canonical", 1, "{}", 1, 10, "digest")

    def test_canonical_finalize_retries_past_a_losing_race(self, store):
        """A competing writer can commit our provenance between our supersede and promote; the retry
        must still promote.

        SQLite's BEGIN IMMEDIATE prevents this in production, so the conflict is injected; the
        retry loop is dialect-agnostic.
        """
        staged = self._staged_over_a_ready_equal(store, "race-prov")

        real_get_connection = store._get_connection
        # Counting commits, not connections: the trailing get_artifact opens
        # one more connection but never commits.
        commits = []

        class _FailsCommitOnce:
            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def commit(self):
                commits.append(1)
                if len(commits) == 1:
                    raise sqlite3.IntegrityError("injected UNIQUE constraint failure")
                return self._inner.commit()

        store._get_connection = lambda: _FailsCommitOnce(real_get_connection())
        try:
            [promoted] = store.finalize_canonical_together([staged])
        finally:
            store._get_connection = real_get_connection

        assert len(commits) == 2, "expected exactly one retry after the conflict"
        assert promoted is not None
        assert promoted.id == "canonical", "must never hand back the foreign winner"
        assert promoted.state == "ready"

    def test_canonical_finalize_surfaces_a_persistent_conflict(self, store):
        """Sustained contention must surface, not report a promotion that did not happen."""
        staged = self._staged_over_a_ready_equal(store, "race-prov")

        real_get_connection = store._get_connection

        class _AlwaysFailsCommit:
            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def commit(self):
                raise sqlite3.IntegrityError("injected UNIQUE constraint failure")

        store._get_connection = lambda: _AlwaysFailsCommit(real_get_connection())
        try:
            with pytest.raises(sqlite3.IntegrityError):
                store.finalize_canonical_together([staged])
        finally:
            store._get_connection = real_get_connection

    def test_canonical_finalize_supersedes_conflicting_ready_row(self, store):
        """One ready row per (tenant, provenance) afterwards, for tenant-scoped rows too."""
        staged = self._staged_over_a_ready_equal(store, "canon-prov")

        [promoted] = store.finalize_canonical_together([staged])
        assert promoted is not None and promoted.state == "ready"

        conn = sqlite3.connect(str(store.db_path))
        ready_ids = [
            r[0]
            for r in conn.execute(
                "SELECT id FROM artifact_versions "
                "WHERE provenance_hash = 'canon-prov' AND state = 'ready'"
            ).fetchall()
        ]
        conn.close()
        assert ready_ids == ["canonical"]  # exactly one ready, the canonical
        # The equivalent is still fetchable by id+version.
        assert store.get_artifact("equiv", 1).state == "superseded"

    def test_set_tag_rejects_cross_tenant(self, store):
        """set_tag enforces ownership like set_alias."""
        store.create_artifact("owned", "p", tenant="acme")
        store.write_blob("owned", 1, b"bytes")
        store.finalize_artifact("owned", 1, "{}", 1, 10)
        with pytest.raises(ArtifactNotFoundError, match="not found") as excinfo:
            store.set_tag("owned", 1, "k", "v", tenant="globex")
        assert "acme" not in str(excinfo.value)

    def test_publish_answers_another_tenant_s_version_as_missing(self, store):
        """publish_artifact named the owner of a ready version, and the state of a building
        one, to a caller of another tenant."""
        store.create_artifact("owned", "p", tenant="acme")
        store.write_blob("owned", 1, b"bytes")
        store.finalize_artifact("owned", 1, "{}", 1, 10)
        store.create_artifact("building", "q", tenant="acme")  # still 'building'
        for artifact_id in ("owned", "building", "nothing"):
            with pytest.raises(ArtifactNotFoundError, match="not found") as excinfo:
                store.publish_artifact(artifact_id, 1, tenant="globex")
            assert "acme" not in str(excinfo.value)
        with pytest.raises(ValueError, match="not readable"):
            store.publish_artifact("building", 1, tenant="acme")

    def test_publish_refuses_a_version_the_caller_sees_but_whose_tenant_is_another(self, store):
        """A tenantless version is visible to every tenant, which may name it; a link is one
        tenant's, so it is refused, but not as missing."""
        store.create_artifact("shared", "p")
        store.write_blob("shared", 1, b"bytes")
        store.finalize_artifact("shared", 1, "{}", 1, 10)
        assert store.set_tag("shared", 1, "k", "v", tenant="acme") is None
        with pytest.raises(ValueError, match="publish it from that tenant") as excinfo:
            store.publish_artifact("shared", 1, tenant="acme")
        assert not isinstance(excinfo.value, ArtifactNotFoundError)
        assert store.publish_artifact("shared", 1).artifact_id == "shared"

    def test_finalize_naming_another_tenant_s_version_answers_it_as_missing(self, store):
        """finalize_and_set_name told another tenant's version (building or ready)
        from a missing one: "belongs to another tenant" against "not found"."""
        store.create_artifact("owned", "p", tenant="acme")
        store.write_blob("owned", 1, _ipc_bytes(1))
        store.create_artifact("done", "q", tenant="acme")
        store.write_blob("done", 1, _ipc_bytes(1))
        store.finalize_artifact("done", 1, "{}", 1, 10)
        for artifact_id in ("owned", "done", "nothing"):
            with pytest.raises(ArtifactNotFoundError, match="not found"):
                store.finalize_and_set_name(artifact_id, 1, "{}", 1, 10, "n", tenant="globex")

    def test_retain_answers_another_tenant_s_version_as_missing(self, store):
        store.create_artifact("owned", "p", tenant="acme")
        store.write_blob("owned", 1, b"bytes")
        store.finalize_artifact("owned", 1, "{}", 1, 10)
        for artifact_id in ("owned", "nothing"):
            with pytest.raises(ArtifactNotFoundError, match="not found"):
                store.retain(artifact_id, 1, kind="pin", holder="h", tenant="globex")

    def test_set_tag_rejects_non_readable(self, store):
        """Tags are only allowed on readable (ready/superseded) artifacts."""
        store.create_artifact("building", "p")  # still 'building'
        with pytest.raises(ValueError, match="not readable"):
            store.set_tag("building", 1, "k", "v")

    def test_delete_artifact_refuses_other_tenant(self, store):
        """delete_artifact refuses to delete another tenant's artifact."""
        store.create_artifact("owned", "p", tenant="acme")
        store.write_blob("owned", 1, b"bytes")
        store.finalize_artifact("owned", 1, "{}", 1, 10)
        assert store.delete_artifact("owned", 1, tenant="globex") is False
        assert store.get_artifact("owned", 1) is not None  # not deleted
        assert store.delete_artifact("owned", 1, tenant="acme") is True

    def test_migration_normalizes_null_tenant_and_dedups(self, artifact_dir):
        """A legacy store with NULL tenants and a duplicate ready row normalizes to '' and collapses
        the duplicate so the uniqueness index holds.
        """
        store = ArtifactStore(artifact_dir)
        store.create_artifact("a1", "h")
        store.write_blob("a1", 1, b"bytes")
        store.finalize_artifact("a1", 1, "{}", 1, 10)

        # Rebuild artifact_versions as the legacy nullable-tenant table, then plant NULL
        # tenants and a second ready row with the same provenance (the duplicate the old
        # NULL-distinct index permitted).
        conn = sqlite3.connect(str(store.db_path))
        _as_legacy_nullable_tenant_table(conn)
        conn.execute("UPDATE artifact_versions SET tenant = NULL")
        conn.execute(
            "INSERT INTO artifact_versions "
            "(id, version, state, provenance_hash, created_at, tenant) "
            "VALUES ('a2', 1, 'ready', 'h', 1.0, NULL)"
        )
        conn.commit()
        conn.close()

        # Reopen -> _init_schema migration runs.
        ArtifactStore(artifact_dir)

        conn = sqlite3.connect(str(store.db_path))
        n_null = conn.execute(
            "SELECT COUNT(*) FROM artifact_versions WHERE tenant IS NULL"
        ).fetchone()[0]
        n_ready = conn.execute(
            "SELECT COUNT(*) FROM artifact_versions WHERE provenance_hash = 'h' AND state = 'ready'"
        ).fetchone()[0]
        conn.close()
        assert n_null == 0  # all normalized to ''
        assert n_ready == 1  # duplicate collapsed

    def test_a_tenant_migration_that_fails_part_way_keeps_the_old_index(self, artifact_dir):
        """DROP INDEX used to commit on its own, so a failure later in the rebuild left the
        store with no uniqueness index at all (and two upgrading processes could interleave)."""
        store = ArtifactStore(artifact_dir)
        store.create_artifact("a1", "h")
        store.write_blob("a1", 1, b"bytes")
        store.finalize_artifact("a1", 1, "{}", 1, 10)
        conn = sqlite3.connect(str(store.db_path))
        _as_legacy_nullable_tenant_table(conn)
        conn.executescript(
            """
            CREATE UNIQUE INDEX idx_tenant_provenance_unique
                ON artifact_versions(tenant, provenance_hash) WHERE state = 'ready';
            UPDATE artifact_versions SET tenant = NULL;
            INSERT INTO artifact_versions (id, version, state, provenance_hash, created_at, tenant)
                VALUES ('a2', 1, 'ready', 'h', 1.0, NULL);
            -- The rebuild supersedes the duplicate ready row; fail it there.
            CREATE TRIGGER fail_the_rebuild BEFORE UPDATE OF state ON artifact_versions
                WHEN NEW.state = 'superseded'
                BEGIN SELECT RAISE(ABORT, 'rebuild failed'); END;
            """
        )
        conn.commit()
        conn.close()

        with pytest.raises(sqlite3.DatabaseError, match="rebuild failed"):
            ArtifactStore(artifact_dir)

        conn = sqlite3.connect(str(store.db_path))
        index = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_tenant_provenance_unique'"
        ).fetchone()
        nulls = conn.execute(
            "SELECT COUNT(*) FROM artifact_versions WHERE tenant IS NULL"
        ).fetchone()[0]
        conn.close()
        assert index is not None
        assert nulls == 2  # nothing of the half-done rebuild was kept


class TestGcSparesCurrentValues:
    """GC must not delete the current value of an artifact id.

    Notebook cell outputs (``nb_{notebook}_cell_{cell}_var_{name}``) are never named, so
    ``get_latest_version`` is their only handle; treating unnamed as garbage would delete every
    notebook's state after the GC cutoff.
    """

    def test_gc_spares_an_unnamed_notebook_cell_artifact(self, store):
        _make_ready_artifact(store, "nb_abc_cell_def_var_model", "prov-nb")

        result = store.garbage_collect(max_idle_days=0)

        assert result["deleted_count"] == 0
        assert store.get_latest_version("nb_abc_cell_def_var_model") is not None

    def test_gc_still_collects_superseded_versions(self, store):
        """Older versions are still collected."""
        _make_ready_artifact(store, "model", "prov-v1")
        store.create_artifact("model", "prov-v2")
        store.write_blob("model", 2, _ipc_bytes(1))
        store.finalize_artifact("model", 2, "{}", 1, 10)  # supersedes v1

        result = store.garbage_collect(max_idle_days=0)

        assert result["deleted_count"] == 1
        assert store.get_artifact("model", 1) is None
        assert store.get_artifact("model", 2) is not None  # current value kept

    def test_gc_spares_the_current_value_while_a_rebuild_is_in_flight(self, store):
        """A rebuild's ``building`` row is the highest version, so "spare MAX(version)" would leave
        the readable value unprotected during the build and after it fails.
        """
        artifact_id = "nb_x_cell_c1_var_df"
        _make_ready_artifact(store, artifact_id, "prov-v1")
        rebuild = store.create_artifact(artifact_id, "prov-v2")

        assert store.garbage_collect(max_idle_days=0)["deleted_count"] == 0
        assert store.get_latest_version(artifact_id).version == 1

        store.fail_artifact(artifact_id, rebuild)
        store.garbage_collect(max_idle_days=0)
        assert store.get_latest_version(artifact_id).version == 1

    def test_collect_latest_opt_in_still_reclaims(self, store):
        _make_ready_artifact(store, "loose", "prov-loose")
        assert store.garbage_collect(max_idle_days=0)["deleted_count"] == 0
        assert store.garbage_collect(max_idle_days=0, collect_latest=True)["deleted_count"] == 1


class TestGcDeletesMetadataBeforeBlobs:
    """Metadata is deleted and committed before best-effort blob removal, so a mid-GC crash leaves
    orphaned bytes, not ready rows without blobs.
    """

    def test_blob_failure_does_not_abort_gc_or_strand_ready_rows(self, store, monkeypatch):
        _make_ready_artifact(store, "model", "prov-v1")
        store.create_artifact("model", "prov-v2")
        store.write_blob("model", 2, _ipc_bytes(1))
        store.finalize_artifact("model", 2, "{}", 1, 10)

        def boom(artifact_id, version):
            raise OSError("backend unavailable")

        monkeypatch.setattr(store.blob_store, "delete_blob", boom)

        result = store.garbage_collect(max_idle_days=0)

        # The run completed and the metadata is gone: no ready row survives pointing at a
        # blob we may or may not have removed.
        assert result["deleted_count"] == 1
        assert store.get_artifact("model", 1) is None

    def test_a_sweep_raising_in_a_later_batch_deletes_what_it_committed(
        self, backend_store, monkeypatch
    ):
        """The committed batches' rows are gone, so no later sweep finds their bytes: they
        go before the error is raised, or never (audit G4)."""
        store = backend_store
        monkeypatch.setattr("vestigo.store._GC_DELETE_BATCH", 1)
        for artifact_id in ("a", "b"):
            version = store.create_artifact(artifact_id, f"prov-{artifact_id}", minted=True)
            store.write_blob(artifact_id, version, _ipc_bytes(1))
            store.finalize_artifact(artifact_id, version, "{}", 1, 10)
        conn = store._get_connection()
        conn.execute("UPDATE artifact_versions SET created_at = 0, last_used_at = 0")
        conn.commit()
        conn.close()
        take = ArtifactStore._take

        def fails_on_b(self, conn, group, *rest):
            if group[0]["id"] == "b":
                raise RuntimeError("the second batch's backend went away")
            return take(self, conn, group, *rest)

        monkeypatch.setattr(ArtifactStore, "_take", fails_on_b)
        with pytest.raises(RuntimeError, match="second batch"):
            store.garbage_collect(max_idle_days=1)

        assert store.get_artifact("a", 1) is None
        assert not store.blob_store.blob_exists("a", 1)
        assert store.blob_store.blob_exists("b", 1)


class TestTenantlessArtifactsAreVisibleToScopedQueries:
    """Tenantless rows are stored as ``''``, so tenant filters must match ``''``, not only NULL.

    Otherwise dedup still resolves these rows while listing, usage, stats, verify and GC cannot see
    them: a permanent leak.
    """

    def _seed(self, store):
        _make_ready_artifact(store, "legacy", "prov-legacy")  # tenantless ('')
        version = store.create_artifact("scoped", "prov-scoped", tenant="team-a")
        store.write_blob("scoped", version, _ipc_bytes(1))
        store.finalize_artifact("scoped", version, "{}", 1, 10)

    def test_tenantless_rows_are_stored_as_empty_string_not_null(self, store):
        self._seed(store)
        artifact = store.get_artifact("legacy", 1)
        assert artifact.tenant == "", "schema stores '' for tenantless rows"

    def test_list_artifacts_includes_legacy_rows(self, store):
        self._seed(store)
        ids = {a.id for a in store.list_artifacts(tenant="team-a")}
        assert "scoped" in ids
        assert "legacy" in ids, "legacy tenantless artifact was invisible to the tenant"

    def test_usage_and_stats_count_legacy_rows(self, store):
        self._seed(store)
        assert store.get_usage(tenant="team-a")["total_versions"] >= 2
        assert store.stats(tenant="team-a")["total_versions"] >= 2

    def test_usage_counts_the_tenant_s_unnamed_versions_and_ids(self, backend_store):
        store = backend_store
        self._seed(store)
        store.create_artifact("elsewhere", "prov-elsewhere", tenant="team-b")
        store.write_blob("elsewhere", 1, _ipc_bytes(1))
        store.finalize_artifact("elsewhere", 1, "{}", 1, 10)
        store.set_name("named", "scoped", 1, tenant="team-a")

        mine = store.get_usage(tenant="team-a", include_tenantless=False)
        assert (mine["unique_artifacts"], mine["unreferenced_count"]) == (1, 0)
        seen = store.get_usage(tenant="team-a")
        assert (seen["unique_artifacts"], seen["unreferenced_count"]) == (2, 1)
        every = store.get_usage()
        assert (every["unique_artifacts"], every["unreferenced_count"]) == (3, 2)

    def test_verify_sees_legacy_rows(self, store):
        self._seed(store)
        store.blob_store.write_blob("legacy", 1, b"not an arrow stream")

        # verify walks the same filter; it must not skip legacy rows.
        [finding] = store.verify_artifacts(tenant="team-a")

        assert (finding["artifact_id"], finding["problem"]) == ("legacy", "invalid_stream")

    def test_gc_can_finally_reach_legacy_rows(self, store):
        """Asserts reachability rather than an exact count, so the GC policy is not encoded here."""
        self._seed(store)
        store.create_artifact("legacy", "prov-legacy-v2")  # supersede v1
        store.write_blob("legacy", 2, _ipc_bytes(1))
        store.finalize_artifact("legacy", 2, "{}", 1, 10)

        store.garbage_collect(max_idle_days=0, tenant="team-a", include_tenantless=True)

        assert store.get_artifact("legacy", 1) is None, (
            "tenant-scoped GC still cannot reach a tenantless artifact"
        )


class TestAnIdTwoComputationsClaim:
    """``import_artifact`` keeps the given id, and notebook ids derive from notebook and cell ids,
    so two people from one repo can send the same id for different cells.
    """

    @staticmethod
    def _record(provenance: str):
        return ArtifactVersion(
            id="nb_shared_cell_c1_var_rows",
            version=1,
            state="ready",
            provenance_hash=provenance,
            schema_json="",
            row_count=0,
            byte_size=5,
            created_at=1.0,
            transform_spec=json.dumps({"executor": "notebook/cell@v1", "params": {}}),
            input_versions="{}",
            principal=None,
            tenant=None,
            content_sha256=None,
        )

    def test_a_repeated_import_of_the_same_computation_is_a_no_op(self, store):
        store.import_artifact(self._record("a" * 64), b"ALICE")

        again = store.import_artifact(self._record("a" * 64), b"ALICE")

        assert again.written is False

    def test_a_different_computation_under_that_id_is_refused(self, store):
        """Keeping the existing row would leave the caller's name, tags and descendants on someone
        else's bytes.
        """
        store.import_artifact(self._record("a" * 64), b"ALICE")

        with pytest.raises(ArtifactImportConflict):
            store.import_artifact(self._record("b" * 64), b"BOBBY")

        assert store.read_blob("nb_shared_cell_c1_var_rows", 1) == b"ALICE"


class TestAnIdIsHeldByOneTenant:
    """A version under another tenant's id becomes that id's latest, which its notebook reads.

    Refused inside the write, since a route's earlier look can go stale before the insert.
    """

    @pytest.mark.parametrize("holder,caller", [("team-b", "team-a"), ("team-b", None), (None, "a")])
    def test_create_refuses_an_id_another_tenant_holds(self, store, holder, caller):
        store.create_artifact("nb_x", "a" * 64, tenant=holder)

        with pytest.raises(ArtifactIdTaken):
            store.create_artifact("nb_x", "b" * 64, tenant=caller)

        assert store.get_artifact("nb_x", 2) is None

    @pytest.mark.parametrize("tenant,again", [("team-a", "team-a"), (None, ""), ("", None)])
    def test_create_appends_to_its_own_tenants_id(self, store, tenant, again):
        store.create_artifact("nb_x", "a" * 64, tenant=tenant)

        assert store.create_artifact("nb_x", "b" * 64, tenant=again) == 2

    @pytest.mark.parametrize("version", [1, 2])
    def test_import_refuses_an_id_another_tenant_holds(self, store, version):
        """Version 1 is the same computation, which used to resolve onto the other tenant's row."""
        held = store.create_artifact("nb_x", "a" * 64, tenant="team-b")
        store.write_blob("nb_x", held, b"TEAMB")
        store.finalize_artifact("nb_x", held, "", row_count=None, byte_size=5)
        record = ArtifactVersion(
            id="nb_x",
            version=version,
            state="ready",
            provenance_hash="a" * 64,
            schema_json="",
            row_count=None,
            byte_size=5,
            created_at=1.0,
            transform_spec=None,
            input_versions=json.dumps({"vestigo://artifact/up@v=1": "up@v=1"}),
            principal=None,
            tenant="team-a",
            content_sha256=None,
        )

        with pytest.raises(ArtifactImportConflict):
            store.import_artifact(record, b"TEAMA")

        assert store.get_artifact("nb_x", 2) is None
        assert store.read_blob("nb_x", 1) == b"TEAMB"
        assert store.get_artifact("nb_x", 1).input_versions is None


class TestTwoIdsOneComputation:
    """A duplicated notebook yields one provenance under two ids.

    Finalizing the second id's run supersedes the first id's row, which keeps its bytes and stays
    that id's current value for its downstream cells.
    """

    A = "nb_A_cell_c1_var_df"
    B = "nb_B_cell_c1_var_df"

    def _both_finalized(self, store):

        _make_ready_artifact(store, self.A, "same-prov")
        vb = store.create_artifact(self.B, "same-prov")
        data = _ipc_bytes(1)
        store.write_blob(self.B, vb, data)
        digest = hashlib.sha256(data).hexdigest()
        # What finalize_cell_outputs does with a cell run's outputs.
        store.finalize_canonical_together([StagedVersion(self.B, vb, "{}", 1, len(data), digest)])
        assert store.get_artifact(self.A, 1).state == "superseded"

    def test_promoting_one_id_leaves_the_other_its_value(self, store):
        self._both_finalized(store)

        a = store.get_latest_version(self.A)
        assert a is not None and a.version == 1
        assert store.read_blob(self.A, a.version) is not None
        assert store.get_latest_version(self.B) is not None
        assert [v.id for v in store.list_latest_by_id_prefix("nb_A_")] == [self.A]

    def test_the_promoted_id_owns_its_bytes(self, store):
        """A is now the superseded one and may be collected; B must not read through it."""
        self._both_finalized(store)

        assert store.blob_store.blob_exists(self.B, 1)
        assert store.delete_artifact(self.A, 1)
        assert store.read_blob(self.B, 1) == _ipc_bytes(1)
        assert store.verify_artifacts() == []

    def test_gc_spares_a_superseded_current_value_during_a_rebuild(self, store):
        self._both_finalized(store)
        store.create_artifact(self.A, "prov-a-edited")  # A reruns after an edit

        assert store.garbage_collect(max_idle_days=0)["deleted_count"] == 0
        assert store.get_latest_version(self.A).version == 1


class TestFinalizeTogether:
    """``finalize_canonical_together``: one cell run's outputs become current all at once."""

    @staticmethod
    def _staged(store, artifact_id: str, provenance: str):
        version = store.create_artifact(artifact_id, provenance)
        store.write_blob(artifact_id, version, b"x")
        return StagedVersion(artifact_id, version, "{}", 1, 1, "digest")

    def test_each_becomes_the_canonical_row_under_its_own_id(self, store):
        _make_ready_artifact(store, "nb_A_cell_c_var_x", "prov-x")  # another id, same result
        _make_ready_artifact(store, "nb_B_cell_c_var_y", "prov-y")  # this id's earlier run
        staged = [
            self._staged(store, "nb_B_cell_c_var_x", "prov-x"),
            self._staged(store, "nb_B_cell_c_var_y", "prov-y"),
        ]

        finalized = store.finalize_canonical_together(staged)

        assert [(v.id, v.version, v.state) for v in finalized] == [
            ("nb_B_cell_c_var_x", 1, "ready"),
            ("nb_B_cell_c_var_y", 2, "ready"),
        ]
        assert store.get_artifact("nb_A_cell_c_var_x", 1).state == "superseded"
        assert store.get_artifact("nb_B_cell_c_var_y", 1).state == "superseded"

    def test_one_that_cannot_be_finalized_finalizes_none(self, store):
        first = self._staged(store, "nb_B_cell_c_var_x", "prov-x")
        second = self._staged(store, "nb_B_cell_c_var_y", "prov-y")
        store.fail_artifact(second.artifact_id, second.version)

        with pytest.raises(ValueError, match="building"):
            store.finalize_canonical_together([first, second])

        assert store.get_artifact(first.artifact_id, first.version).state == "building"


class TestAReadyRowHasItsBytes:
    """A row becomes ready only with bytes stored: a cache hit would serve nothing."""

    @pytest.mark.parametrize("digest", [None, "d" * 64], ids=["hashed", "digest-given"])
    def test_a_finalize_with_no_bytes_is_refused_and_stays_building(self, backend_store, digest):
        store = backend_store
        version = store.create_artifact("x", "prov-x")

        with pytest.raises(ValueError, match="no bytes stored"):
            store.finalize_and_set_name(
                "x", version, "{}", 0, 10, name="latest", content_sha256=digest
            )

        assert store.get_artifact("x", version).state == "building"
        assert store.find_by_provenance("prov-x") is None
        assert store.get_name("latest") is None

    def test_a_build_s_bytes_are_looked_for_under_its_attempt(self, backend_store):
        store = backend_store
        built = store.create_artifact("built", "prov-built")
        store.write_blob("built", built, b"bytes", attempt=_WINNER)
        lost = store.create_artifact("lost", "prov-lost")
        store.write_blob("lost", lost, b"bytes")  # not under the attempt it names

        store.finalize_artifact("built", built, "{}", 0, 5, "d" * 64, blob_attempt=_WINNER)
        with pytest.raises(ValueError, match="no bytes stored"):
            store.finalize_artifact("lost", lost, "{}", 0, 5, "d" * 64, blob_attempt=_WINNER)

        assert store.get_artifact("built", built).state == "ready"
        assert store.get_artifact("lost", lost).state == "building"

    def test_a_duplicate_reads_its_canonical_s_bytes_and_needs_none(self, backend_store):
        store = backend_store
        canonical = _finished(store, "first", "prov-same")
        duplicate = store.create_artifact("second", "prov-same")

        assert store.finalize_artifact("second", duplicate, "{}", 0, 5).id == "first"

        assert store.get_artifact("second", duplicate).state == "superseded"
        assert store.read_blob("second", duplicate) == store.read_blob("first", canonical)

    def test_outputs_finalized_together_are_refused_together_when_one_has_none(self, backend_store):
        store = backend_store
        written = store.create_artifact("written", "prov-w")
        store.write_blob("written", written, b"x")
        empty = store.create_artifact("empty", "prov-e")
        staged = [
            StagedVersion("written", written, "{}", 1, 1, "d" * 64),
            StagedVersion("empty", empty, "{}", 1, 1, "d" * 64),
        ]

        with pytest.raises(ValueError, match="empty@v=1 has no bytes stored"):
            store.finalize_canonical_together(staged)

        assert store.get_artifact("written", written).state == "building"
        assert store.get_artifact("empty", empty).state == "building"


def _rebuild_after_first_lookup(store, monkeypatch, artifact_id: str, provenance: str) -> None:
    """Land a rebuild of ``artifact_id``, superseding what the first provenance lookup returns."""
    find = store.find_by_provenance
    landed = []

    def find_then_rebuild(*args, **kwargs):
        found = find(*args, **kwargs)
        if not landed:
            landed.append(True)
            version = store.create_artifact(artifact_id, provenance)
            store.write_blob(artifact_id, version, b"bytes")
            store.finalize_artifact(artifact_id, version, "{}", 1, 10, content_sha256="e" * 64)
        return found

    monkeypatch.setattr(store, "find_by_provenance", find_then_rebuild)


class TestAFinalizeAnotherProcessFinished:
    def test_it_answers_and_names_as_a_retry_would(self, backend_store, monkeypatch):
        # Between this call's lookup and its write, another id with the provenance lands
        # and another process finalizes this version, into a pointer at that one.
        store = backend_store
        for artifact_id in ("a1", "b1"):
            store.create_artifact(artifact_id, "prov-1")
            store.write_blob(artifact_id, 1, b"x")
        find = store.find_by_provenance
        landed = []

        def find_then_finish_elsewhere(*args, **kwargs):
            found = find(*args, **kwargs)
            if not landed:
                landed.append(True)
                store.finalize_artifact("b1", 1, "{}", 1, 1)
                store.finalize_artifact("a1", 1, "{}", 1, 1)
            return found

        monkeypatch.setattr(store, "find_by_provenance", find_then_finish_elsewhere)

        result = store.finalize_and_set_name("a1", 1, "{}", 1, 1, name="the-name")

        assert (result.id, result.version, result.state) == ("b1", 1, "ready")
        assert store.get_artifact("a1", 1).state == "superseded"
        name = store.get_name("the-name")
        assert (name.artifact_id, name.version) == ("b1", 1)


class TestFindReadyAndSetName:
    def test_it_names_the_ready_version(self, store):
        _make_ready_artifact(store, "a1", "prov-1")

        found = store.find_ready_and_set_name("prov-1", "the-name")

        assert (found.id, found.version) == ("a1", 1)
        name = store.get_name("the-name")
        assert (name.artifact_id, name.version) == ("a1", 1)

    def test_nothing_ready_names_nothing(self, store):
        store.create_artifact("a1", "prov-1")

        assert store.find_ready_and_set_name("prov-1", "the-name") is None
        assert store.get_name("the-name") is None

    def test_a_rebuild_between_the_lookup_and_the_name_gets_the_name(self, store, monkeypatch):
        _make_ready_artifact(store, "a1", "prov-1")
        _rebuild_after_first_lookup(store, monkeypatch, "a1", "prov-1")

        found = store.find_ready_and_set_name("prov-1", "the-name")

        assert (found.id, found.version, found.state) == ("a1", 2, "ready")
        name = store.get_name("the-name")
        assert (name.artifact_id, name.version) == ("a1", 2)
        assert store.get_artifact("a1", 1).state == "superseded"


class TestWholeStoreReads:
    """``tenant`` means the default tenant when ``None``; every tenant only when left out."""

    def _seed(self, store):
        _make_ready_artifact(store, "up", "prov-up")
        for tenant, artifact_id in ((None, "mine"), ("acme", "theirs")):
            version = store.create_artifact(
                artifact_id,
                f"prov-{artifact_id}",
                input_versions={"vestigo://name/model@champion": "up@v=1"},
                tenant=tenant,
            )
            store.write_blob(artifact_id, version, _ipc_bytes(1))
            store.finalize_artifact(artifact_id, version, "{}", 1, 10)

    def test_find_dependents(self, store):
        self._seed(store)

        assert {d.id for d, _ in store.find_dependents("up", 1)} == {"mine", "theirs"}
        assert [d.id for d, _ in store.find_dependents("up", 1, tenant=None)] == ["mine"]
        assert [d.id for d, _ in store.find_dependents("up", 1, tenant="acme")] == ["theirs"]

    def test_find_dependents_is_exact_about_case(self, backend_store):
        # SQLite's LIKE folds ASCII case; Postgres's does not.
        for artifact_id in ("up", "UP"):
            _make_ready_artifact(backend_store, artifact_id, f"prov-{artifact_id}")
        for artifact_id, read in (("reads-up", "up@v=1"), ("reads-UP", "UP@v=1")):
            version = backend_store.create_artifact(
                artifact_id, f"prov-{artifact_id}", input_versions={f"in-{read}": read}
            )
            backend_store.write_blob(artifact_id, version, b"bytes")
            backend_store.finalize_artifact(artifact_id, version, "{}", 1, 10)

        for upstream in ("up", "UP"):
            dependents = backend_store.find_dependents(upstream, 1)
            assert [(d.id, used) for d, used in dependents] == [
                (f"reads-{upstream}", f"{upstream}@v=1")
            ]

    def test_find_dependents_tells_apart_ids_that_share_a_prefix(self, backend_store):
        for artifact_id in ("base-1", "base-10"):
            _make_ready_artifact(backend_store, artifact_id, f"prov-{artifact_id}")
        version = backend_store.create_artifact(
            "reader",
            "prov-reader",
            input_versions={
                "vestigo://artifact/base-10@v=1": "base-10@v=1",
                "vestigo://artifact/base-1@v=1": "base-1@v=1",
            },
        )
        backend_store.write_blob("reader", version, b"bytes")
        backend_store.finalize_artifact("reader", version, "{}", 1, 10)

        dependents = backend_store.find_dependents("base-1", 1)

        assert [(d.id, used) for d, used in dependents] == [("reader", "base-1@v=1")]

    def test_find_dependents_reads_an_underscore_in_the_id_literally(self, backend_store):
        # ``_`` is a LIKE wildcard: ``nb_a`` must not find what read ``nbXa``.
        version = backend_store.create_artifact(
            "reader", "prov-reader", input_versions={"vestigo://artifact/nbXa@v=1": "nbXa@v=1"}
        )
        backend_store.write_blob("reader", version, b"bytes")
        backend_store.finalize_artifact("reader", version, "{}", 1, 10)

        assert backend_store.find_dependents("nb_a", 1) == []
        assert [d.id for d, _ in backend_store.find_dependents("nbXa", 1)] == ["reader"]

    def test_list_name_reads_leaves_out_a_version_still_building(self, store):
        self._seed(store)
        store.create_artifact(
            "building", "prov-building", input_versions={"vestigo://name/model@champion": "up@v=1"}
        )

        assert {r[1] for r in store.list_name_reads()} == {"mine", "theirs"}

    def test_list_name_reads(self, store):
        self._seed(store)

        assert {r[1] for r in store.list_name_reads()} == {"mine", "theirs"}
        assert store.list_name_reads(tenant=None) == [(None, "mine", "model@champion")]
        assert store.list_name_reads(tenant="acme") == [("acme", "theirs", "model@champion")]


class TestVersionsOfComputation:
    """Every output of one bound computation can be found by its ``computation_key``."""

    def test_the_outputs_of_a_computation_are_found_per_tenant(self, store):
        for artifact_id, tenant in (("model", None), ("metrics", None), ("theirs", "acme")):
            version = store.create_artifact(
                artifact_id, f"prov-{artifact_id}", tenant=tenant, computation_key="comp-1"
            )
            store.write_blob(artifact_id, version, _ipc_bytes(1))
            store.finalize_artifact(artifact_id, version, "{}", 1, 10)
        _make_ready_artifact(store, "other", "prov-other")
        store.create_artifact("building", "prov-b", computation_key="comp-1")
        store.create_artifact("twin", "prov-model")
        store.write_blob("twin", 1, _ipc_bytes(1))
        store.finalize_canonical_together([StagedVersion("twin", 1, "{}", 1, 10, "d")])

        found = store.versions_of_computation("comp-1")

        assert [(v.id, v.state) for v in found] == [("model", "superseded"), ("metrics", "ready")]
        assert [v.id for v in store.versions_of_computation("comp-1", tenant="acme")] == ["theirs"]
        assert store.versions_of_computation("comp-2") == []


class TestSetDefinitions:
    """A version is attributed only to a node stored in its tenant's scope."""

    def _node(self, store, tenant=None):
        return store.graph.put_batch([NodeSpec("test/cell", b"x")], tenant=tenant)[0]

    def test_a_definition_is_recorded_in_the_versions_tenant(self, store):
        node = self._node(store, tenant="t1")
        store.create_artifact("out", "prov-1", tenant="t1")
        store.create_artifact("out2", "prov-2")

        store.set_definitions({("out", 1): node, ("out2", 1): node}, tenant="t1")

        assert store.definition_of("out", 1, tenant="t1") == node
        assert store.definition_of("out2", 1) is None

    def test_a_node_from_another_scope_or_none_at_all_is_refused(self, store):
        theirs = self._node(store, tenant="t2")
        store.create_artifact("out", "prov-1", tenant="t1")
        store.create_artifact("out2", "prov-2", tenant="t1")
        mine = self._node(store, tenant="t1")

        with pytest.raises(ValueError, match="not in the store"):
            store.set_definitions({("out", 1): mine, ("out2", 1): theirs}, tenant="t1")
        with pytest.raises(ValueError, match="not in the store"):
            store.set_definitions({("out", 1): "f" * 64}, tenant="t1")
        with pytest.raises(ValueError, match="not a node id"):
            store.set_definitions({("out", 1): "zz"}, tenant="t1")
        assert store.definition_of("out", 1, tenant="t1") is None


class TestIdPrefixListing:
    def test_a_prefix_with_like_wildcards_matches_itself_only(self, store):
        _make_ready_artifact(store, "a_b", "prov-1")
        _make_ready_artifact(store, "axb", "prov-2")
        _make_ready_artifact(store, "a%b", "prov-3")

        assert [v.id for v in store.list_latest_by_id_prefix("a_")] == ["a_b"]
        assert [v.id for v in store.list_versions_by_id_prefix("a%")] == ["a%b"]


class TestUriScheme:
    """The consumer's scheme reaches the rows: what the store writes and what it matches."""

    @pytest.fixture(autouse=True)
    def _default_scheme_after(self):
        yield
        uris.set_uri_scheme(uris.DEFAULT_URI_SCHEME)

    def test_name_reads_and_lineage_follow_the_consumers_scheme(self, store):
        uris.set_uri_scheme("strata")
        spec = TransformSpec(executor="cell@v1", params={}, inputs=[])
        store.create_artifact("scan", "p-scan", spec)
        store.write_blob("scan", 1, b"bytes")
        store.finalize_artifact("scan", 1, "{}", row_count=0, byte_size=0)
        edges = {"strata://artifact/scan@v=1": "scan@v=1", "strata://name/taxi/model": "m@v=1"}
        store.create_artifact("top", "p-top", spec, input_versions=edges)
        store.write_blob("top", 1, b"bytes")
        store.finalize_artifact("top", 1, "{}", row_count=0, byte_size=0)

        assert store.list_name_reads() == [(None, "top", "taxi/model")]
        ancestors = store.ancestor_transform_specs(store.get_artifact("top", 1), max_depth=10)
        assert ancestors == [spec.canonical_json]
        # Under the default scheme the same rows are foreign URIs: no name read, no edge.
        uris.set_uri_scheme(uris.DEFAULT_URI_SCHEME)
        assert store.list_name_reads() == []
        assert store.ancestor_transform_specs(store.get_artifact("top", 1), max_depth=10) == []


# --- Audit 0.2.0, store lane ---------------------------------------------------------

_OCTETS = TransformSpec(
    executor="t@v1", params={"content_type": "application/octet-stream"}, inputs=[]
)


def _finished(store, artifact_id: str, provenance: str, data: bytes | None = None, **kwargs) -> int:
    """A ready version holding *data* (one Arrow row by default)."""
    version = store.create_artifact(artifact_id, provenance, **kwargs)
    store.write_blob(artifact_id, version, _ipc_bytes(1) if data is None else data)
    store.finalize_artifact(artifact_id, version, "{}", None, 10)
    return version


def _row(store, artifact_id: str, version: int):
    conn = store._get_connection()
    try:
        return conn.execute(
            "SELECT state, superseded_by, last_used_at FROM artifact_versions "
            "WHERE id = ? AND version = ?",
            (artifact_id, version),
        ).fetchone()
    finally:
        conn.close()


def _record(artifact_id: str, version: int, provenance: str, state: str = "ready", **kwargs):
    return ArtifactVersion(
        id=artifact_id,
        version=version,
        state=state,
        provenance_hash=provenance,
        transform_spec=_OCTETS.canonical_json,
        created_at=1.0,
        **kwargs,
    )


class _Racing:
    """A store on each backend, and a competitor on its database that never waits."""

    @pytest.fixture
    def store(self, backend_store):
        return backend_store

    @pytest.fixture
    def competitor(self, store):
        competitor = _no_wait_store(store)
        yield competitor
        competitor.dialect.close()


class TestWhatADeleteLeavesBehind:
    """A pending change's target is not stood in for by one built later under its number."""

    @staticmethod
    def _ready(store, provenance: str, data: bytes) -> int:
        version = store.create_artifact("x", provenance)
        store.write_blob("x", version, data)
        store.finalize_artifact("x", version, "{}", 0, len(data))
        return version

    def test_a_version_a_pending_change_targets_is_deleted_only_once_it_is_rejected(
        self, backend_store
    ):
        store = backend_store
        self._ready(store, "prov-1", b"one")
        reviewed = self._ready(store, "prov-2", b"reviewed")
        store.request_alias_change("m", "prod", "set", "x", reviewed, actor="alice")

        with pytest.raises(ValueError, match="pending change to m@prod"):
            store.delete_artifact("x", reviewed)
        assert store.get_artifact("x", reviewed) is not None

        store.reject_alias_change("m", "prod", actor="bob")
        assert store.delete_artifact("x", reviewed)


class TestDeleteAgainstADuplicateFinalize(_Racing):
    """A duplicate's finalize and a delete of its canonical, in every order, leave the
    duplicate reading bytes (audit SR-B)."""

    def test_a_delete_waits_while_the_duplicate_points_at_the_canonical(
        self, store, competitor, monkeypatch
    ):
        _finished(store, "c1", "dup")
        version = store.create_artifact("p1", "dup")
        store.write_blob("p1", version, _ipc_bytes(1))
        refused = []
        supersede = ArtifactStore._supersede_duplicate

        def delete_meanwhile(self, conn, *args):
            try:
                competitor.delete_artifact("c1", 1)
            except competitor.dialect.operational_error as exc:
                refused.append(exc)
            return supersede(self, conn, *args)

        monkeypatch.setattr(ArtifactStore, "_supersede_duplicate", delete_meanwhile)
        overtaken = store.finalize_artifact("p1", version, "{}", None, 10)
        monkeypatch.undo()

        assert (overtaken.id, overtaken.version) == ("c1", 1)
        assert len(refused) == 1, "the canonical was not locked"
        assert store.delete_artifact("c1", 1)
        assert store.read_blob("p1", version) == _ipc_bytes(1)
        assert store.verify_artifacts() == []

    def test_a_canonical_deleted_after_the_lookup_leaves_the_duplicate_ready(
        self, store, competitor, monkeypatch
    ):
        _finished(store, "c1", "dup")
        version = store.create_artifact("p1", "dup")
        store.write_blob("p1", version, _ipc_bytes(1))
        find = store.find_by_provenance

        def found_then_deleted(*args, **kwargs):
            found = find(*args, **kwargs)
            if found is not None and found.id == "c1":
                competitor.delete_artifact("c1", 1)
            return found

        monkeypatch.setattr(store, "find_by_provenance", found_then_deleted)
        result = store.finalize_artifact("p1", version, "{}", None, 10)
        monkeypatch.undo()

        assert (result.id, result.version, result.state) == ("p1", version, "ready")
        assert store.read_blob("p1", version) == _ipc_bytes(1)
        assert store.verify_artifacts() == []

    def test_a_pointer_landing_during_the_copies_gets_a_copy_too(
        self, store, competitor, monkeypatch
    ):
        _finished(store, "c1", "dup")
        _finished(store, "p1", "dup")
        assert _row(store, "p1", 1)["superseded_by"] == "c1@v=1"
        version = store.create_artifact("p2", "dup")
        store.write_blob("p2", version, _ipc_bytes(1))
        reclaim = ArtifactStore._reclaim_blob
        landed = []

        def land_another(self, *args):
            if not landed:
                landed.append(competitor.finalize_artifact("p2", version, "{}", None, 10))
            return reclaim(self, *args)

        monkeypatch.setattr(ArtifactStore, "_reclaim_blob", land_another)
        assert store.delete_artifact("c1", 1)
        monkeypatch.undo()

        assert landed[0].id == "c1"
        assert store.read_blob("p1", 1) == _ipc_bytes(1)
        assert store.read_blob("p2", version) == _ipc_bytes(1)
        assert store.verify_artifacts() == []

    def test_a_delete_before_the_duplicate_drops_its_own_blob_leaves_the_copy(
        self, store, competitor, monkeypatch
    ):
        _finished(store, "c1", "dup")
        version = store.create_artifact("p1", "dup")
        store.write_blob("p1", version, _ipc_bytes(1))
        delete = store.blob_store.delete_blob

        def canonical_deleted_first(blob_id, blob_version):
            if (blob_id, blob_version) == ("p1", version):
                assert competitor.delete_artifact("c1", 1)
            return delete(blob_id, blob_version)

        # Between the duplicate's commit and its delete of the blob it no longer reads.
        monkeypatch.setattr(store.blob_store, "delete_blob", canonical_deleted_first)
        store.finalize_artifact("p1", version, "{}", None, 10)
        monkeypatch.undo()

        assert store.read_blob("p1", version) == _ipc_bytes(1)
        assert store.verify_artifacts() == []

    def test_a_refused_delete_leaves_no_copy_behind(self, store):
        _finished(store, "c1", "dup")
        _finished(store, "p1", "dup")
        store.publish_artifact("c1", 1)
        blobs = sorted(path.name for path in store.blob_store.blobs_dir.iterdir())

        with pytest.raises(ValueError, match="is published"):
            store.delete_artifact("c1", 1)

        assert sorted(path.name for path in store.blob_store.blobs_dir.iterdir()) == blobs
        assert _row(store, "p1", 1)["superseded_by"] == "c1@v=1"


class TestTheGapRuleMidSweep(_Racing):
    """A name or a use landing on a lower version during a sweep keeps the id's top
    version too, so no version number is reused (audit SR-A)."""

    @pytest.mark.parametrize("landing", ["name", "read"])
    def test_the_top_version_stays_with_the_lower_one(
        self, store, competitor, monkeypatch, landing
    ):
        _finished(store, "x", "prov-1")
        _finished(store, "x", "prov-2")
        _idle_everything(store)
        gaps = ArtifactStore._without_version_gaps
        landed = []

        def land(conn, chosen):
            if not landed:
                landed.append(True)
                if landing == "name":
                    competitor.set_name("keep", "x", 1)
                else:
                    competitor.read_blob("x", 1)
            return gaps(conn, chosen)

        monkeypatch.setattr(ArtifactStore, "_without_version_gaps", staticmethod(land))
        result = store.garbage_collect(max_idle_days=30, collect_latest=True)
        monkeypatch.undo()

        assert landed and result["deleted_count"] == 0
        assert store.get_artifact("x", 2) is not None
        assert store.create_artifact("x", "prov-3") == 3


class TestAHoldAfterTheClaim(_Racing):
    """A pin or a publication reaching a version the sweep claimed is refused, not
    deleted with it (audit SR-E)."""

    @pytest.mark.parametrize("hold", ["retain", "publish"])
    def test_the_hold_is_refused_while_the_claim_holds_the_row(self, store, competitor, hold):
        _finished(store, "gone", "prov-gone")
        _idle_everything(store)
        children = store._delete_versions_children
        refused = []

        def hold_meanwhile(conn, keys):
            for artifact_id, version in keys:
                try:
                    if hold == "retain":
                        competitor.retain(artifact_id, version, kind="pin", holder="review")
                    else:
                        competitor.publish_artifact(artifact_id, version)
                except competitor.dialect.operational_error as exc:
                    refused.append(exc)
            children(conn, keys)

        store._delete_versions_children = hold_meanwhile
        result = store.garbage_collect(max_idle_days=0, collect_latest=True)

        assert result["deleted_count"] == 1
        assert len(refused) == 1, "the hold landed on a claimed version"
        assert store.retention_roots() == []
        assert store.list_publications(include_revoked=True) == []


class TestABatchTimeCap:
    def test_a_slow_reachability_read_does_not_shrink_a_batch(self, store, monkeypatch):
        """The cap times a batch's claims, not its re-read of reachability: a re-read
        that alone outlasted it left a batch, and a re-read, per group."""
        for i in range(5):
            _finished(store, f"lone{i}", f"p-lone{i}")
        _idle_everything(store)
        holds = ArtifactStore._holds
        reads = []

        def slow_holds(self, conn, **kwargs):
            reads.append(True)
            time.sleep(0.25)
            return holds(self, conn, **kwargs)

        monkeypatch.setattr("vestigo.store._GC_BATCH_SECONDS", 0.2)
        monkeypatch.setattr(ArtifactStore, "_holds", slow_holds)
        result = store.garbage_collect(max_idle_days=0, collect_latest=True)

        assert result["deleted_count"] == 5
        assert len(reads) == 2, "the selection's read, then one batch's"


_READS_UP_1 = {"vestigo://artifact/up@v=1": "up@v=1"}


def _used_ago(store, artifact_id: str, seconds: float, version: int | None = None) -> None:
    """*artifact_id*'s versions (or its *version*) made and last used *seconds* ago."""
    conn = store._get_connection()
    try:
        conn.execute(
            "UPDATE artifact_versions SET created_at = ?, last_used_at = ? WHERE id = ?"
            + ("" if version is None else " AND version = ?"),
            (time.time() - seconds, time.time() - seconds, artifact_id)
            + (() if version is None else (version,)),
        )
        conn.commit()
    finally:
        conn.close()


def _swept(store, keys, **kwargs) -> set[tuple[str, int]]:
    """Which of *keys* a sweep takes, after checking its dry run named the same."""
    planned = store.garbage_collect(dry_run=True, **kwargs)["collected"]
    store.garbage_collect(**kwargs)
    gone = {key for key in keys if store.get_artifact(*key) is None}
    assert gone == {(r["artifact_id"], r["version"]) for r in planned}
    return gone


class TestACollectableVersionKeptHoldsItsInputs(_Racing):
    """A ``collectable`` version the sweep keeps anyway is still its id's current value,
    so it holds its inputs: only one the sweep takes stops being a root."""

    @pytest.fixture
    def up(self, store):
        """``up@v=1``, which the readers read, and ``up@v=2``, up's current value."""
        _finished(store, "up", "p-up-1")
        _finished(store, "up", "p-up-2")
        _used_ago(store, "up", 86400)
        return [("up", 1), ("up", 2)]

    @pytest.mark.parametrize("policy", [{"keep_superseded": 0}, {"max_idle_days": 0}])
    def test_the_floor_keeps_a_reader_and_its_input(self, store, up, policy):
        _finished(store, "reader", "p-r", input_versions=_READS_UP_1)
        _used_ago(store, "reader", 60)

        gone = _swept(
            store,
            [*up, ("reader", 1)],
            collectable=[("reader", 1)],
            min_idle_seconds=3600,
            **policy,
        )

        assert gone == set()

    def test_a_reader_the_sweep_takes_frees_its_input_in_the_same_pass(self, store, up):
        _finished(store, "reader", "p-r", input_versions=_READS_UP_1)
        _used_ago(store, "reader", 86400)

        gone = _swept(
            store,
            [*up, ("reader", 1)],
            collectable=[("reader", 1)],
            keep_superseded=0,
            min_idle_seconds=3600,
        )

        assert gone == {("reader", 1), ("up", 1)}

    def test_the_gap_rule_keeps_a_top_version_and_its_input(self, store, up):
        _finished(store, "R", "p-r-1")
        _finished(store, "R", "p-r-2", input_versions=_READS_UP_1)
        _used_ago(store, "R", 86400)
        store.retain("R", 1, kind="pin", holder="review")

        gone = _swept(store, [*up, ("R", 1), ("R", 2)], collectable=[("R", 2)], keep_superseded=0)

        assert gone == set()

    def test_what_a_kept_reader_holds_is_not_counted_by_keep_superseded(self, store, up):
        """``up@v=1`` is up's one spare version once the reader holds ``up@v=2``."""
        _finished(store, "up", "p-up-3")
        _used_ago(store, "up", 86400)
        _finished(store, "reader", "p-r", input_versions={"vestigo://artifact/up@v=2": "up@v=2"})
        _used_ago(store, "reader", 60)

        gone = _swept(
            store,
            [*up, ("up", 3), ("reader", 1)],
            collectable=[("reader", 1)],
            keep_superseded=1,
            min_idle_seconds=3600,
        )

        assert gone == set()

    @pytest.mark.parametrize("batch", [1, None], ids=["row-a-batch", "one-batch"])
    @pytest.mark.parametrize("reader", ["reader", "zreader"])
    def test_a_reader_kept_mid_sweep_holds_its_input(
        self, store, competitor, up, monkeypatch, reader, batch
    ):
        """A read after the selection keeps the reader, which the sweep takes before what
        it read whichever id sorts first; reachability then holds ``up@v=1``, in the
        reader's batch as in a later one."""
        _finished(store, reader, "p-r", input_versions=_READS_UP_1)
        _used_ago(store, reader, 86400)
        if batch:
            monkeypatch.setattr("vestigo.store._GC_DELETE_BATCH", batch)
        gaps = ArtifactStore._without_version_gaps
        landed = []

        def read_after_choosing(conn, chosen):
            if not landed:
                landed.append(True)
                competitor.read_blob(reader, 1)
            return gaps(conn, chosen)

        monkeypatch.setattr(
            ArtifactStore, "_without_version_gaps", staticmethod(read_after_choosing)
        )
        result = store.garbage_collect(collectable=[(reader, 1)], keep_superseded=0)
        monkeypatch.undo()

        assert landed and result["deleted_count"] == 0
        assert store.get_artifact(reader, 1) is not None
        assert store.get_artifact("up", 1) is not None

    def test_rows_that_need_each_other_gone_first_are_one_group(self):
        """``z@1`` read ``a@1``, then ``a@2`` read ``z@1``: with ``a``'s versions, a cycle
        no order of single rows can take; ``b@1`` reads none of them and goes alone."""
        keys = [("a", 1), ("a", 2), ("z", 1), ("b", 1)]
        chosen = {key: {"key": key, "superseded_by": None} for key in keys}
        reads = [(("z", 1), ("a", 1)), (("a", 2), ("z", 1))]

        groups = [[row["key"] for row in group] for group in _deletion_order(chosen, [], reads)]

        assert groups == [[("a", 1), ("z", 1), ("a", 2)], [("b", 1)]]

    def test_a_spared_collectable_value_holds_its_inputs(self, store, up):
        _finished(store, "reader", "p-r", input_versions=_READS_UP_1)
        _used_ago(store, "reader", 86400)

        gone = _swept(
            store,
            [*up, ("reader", 1)],
            collectable=[("reader", 1)],
            spare=[("reader", 1)],
            keep_superseded=0,
        )

        assert gone == set()

    @pytest.mark.parametrize(
        ("kept", "walks"), [(("reader", 1), 2), (("up", 1), 1)], ids=["current", "superseded"]
    )
    def test_only_a_kept_current_value_costs_another_pass(
        self, store, up, monkeypatch, kept, walks
    ):
        """The holds are read once; a walk is repeated only for a kept current value,
        the one kind of version whose release changes what is held."""
        _finished(store, "reader", "p-r", input_versions=_READS_UP_1)
        _used_ago(store, kept[0], 60)
        loads, walks_seen = [], []
        holds, reachable = ArtifactStore._holds, _Holds.reachable

        def load(self, *args, **kwargs):
            loads.append(True)
            return holds(self, *args, **kwargs)

        def walk(self, *args):
            walks_seen.append(True)
            return reachable(self, *args)

        monkeypatch.setattr(ArtifactStore, "_holds", load)
        monkeypatch.setattr(_Holds, "reachable", walk)

        store.garbage_collect(collectable=[kept], min_idle_seconds=3600, dry_run=True)

        assert (len(loads), len(walks_seen)) == (1, walks)


_POINTER_WRITERS = {
    "alias": lambda s: s.set_alias("m", "champion", "d", 1),
    "tag": lambda s: s.set_tag("d", 1, "stage", "prod"),
    "request": lambda s: s.request_alias_change("m", "champion", "set", artifact_id="d", version=1),
    "name": lambda s: s.set_name("n", "d", 1),
}


def _after_choosing(monkeypatch, act) -> list[bool]:
    """*act*, another process's, once the sweep has chosen, before it claims."""
    gaps = ArtifactStore._without_version_gaps
    landed: list[bool] = []

    def acting(conn, chosen):
        if not landed:
            landed.append(True)
            act()
        return gaps(conn, chosen)

    monkeypatch.setattr(ArtifactStore, "_without_version_gaps", staticmethod(acting))
    return landed


def _read_after_choosing(monkeypatch, competitor, key: tuple[str, int]) -> list[bool]:
    """A read of *key* by another process once the sweep has chosen, before it claims."""
    return _after_choosing(monkeypatch, lambda: competitor.read_blob(*key))


class TestASweepLeavesNoCurrentValueMissingAnInput(_Racing):
    """After any sweep, every current value still has what it read and requires: rows
    that need each other gone first go together or not at all, and the version that a
    collected current value leaves current holds its inputs (audit of 2026-11-08)."""

    @pytest.fixture(params=["reads-a-lower", "requires-and-reads-lower"])
    def own_id(self, request, store):
        """A current value reading (and requiring) lower versions of its own id: the gap
        rule takes the lower ones first, and the reader wants to go before them."""
        if request.param == "reads-a-lower":
            _finished(store, "a", "p1")
            _finished(store, "a", "p2", input_versions={"vestigo://artifact/a@v=1": "a@v=1"})
            reader, keys = ("a", 2), [("a", 1), ("a", 2)]
        else:
            _finished(store, "a", "p1")
            _finished(store, "a", "p2")
            _finished(
                store,
                "a",
                "p3",
                requires=[("a", 1)],
                input_versions={"vestigo://artifact/a@v=2": "a@v=2"},
            )
            reader, keys = ("a", 3), [("a", 1), ("a", 2), ("a", 3)]
        _used_ago(store, "a", 86400)
        return reader, keys

    def test_versions_reading_their_own_id_go_together(self, store, own_id):
        reader, keys = own_id

        gone = _swept(store, keys, collectable=[reader], keep_superseded=0)

        assert gone == set(keys)

    @pytest.mark.parametrize("batch", [1, None], ids=["row-a-batch", "one-batch"])
    def test_one_kept_mid_sweep_keeps_what_it_reads(
        self, store, competitor, own_id, monkeypatch, batch
    ):
        reader, keys = own_id
        if batch:
            monkeypatch.setattr("vestigo.store._GC_DELETE_BATCH", batch)
        landed = _read_after_choosing(monkeypatch, competitor, reader)

        result = store.garbage_collect(collectable=[reader], keep_superseded=0)
        monkeypatch.undo()

        assert landed and result["deleted_count"] == 0
        assert all(store.get_artifact(*key) is not None for key in keys)

    def test_a_lower_version_kept_mid_sweep_keeps_the_group_holding_its_id_s_top(
        self, store, competitor, monkeypatch
    ):
        """``a@v=3`` read ``a@v=2``, so the two go together; ``a@v=1``, read before its
        claim, stays, and the top goes only once no lower version is left: else the
        next ``create_artifact`` would reuse its number."""
        for provenance in ("p1", "p2"):
            _finished(store, "a", provenance)
        _finished(store, "a", "p3", input_versions={"vestigo://artifact/a@v=2": "a@v=2"})
        _used_ago(store, "a", 86400)
        landed = _read_after_choosing(monkeypatch, competitor, ("a", 1))

        result = store.garbage_collect(collectable=[("a", 3)], keep_superseded=0)
        monkeypatch.undo()

        assert landed and result["deleted_count"] == 0
        assert [store.get_artifact("a", v) is not None for v in (1, 2, 3)] == [True] * 3

    @pytest.fixture
    def under_a_failed_rebuild(self, store):
        """``x@v=2`` is x's current value and collectable, ``x@v=3`` a failed rebuild, and
        ``x@v=1`` read ``y@v=1``: once ``x@v=2`` goes, ``x@v=1`` is what x resolves to."""
        for provenance in ("y1", "y2", "y3"):
            _finished(store, "y", provenance)
        _finished(store, "x", "x1", input_versions={"vestigo://artifact/y@v=1": "y@v=1"})
        _finished(store, "x", "x2")
        store.fail_artifact("x", store.create_artifact("x", "x3"))
        _used_ago(store, "x", 86400)
        _used_ago(store, "y", 86400)
        return [("x", 1), ("x", 2), ("y", 1), ("y", 2), ("y", 3)]

    def test_the_version_left_current_holds_its_inputs(self, store, under_a_failed_rebuild):
        _used_ago(store, "x", 60, version=1)

        gone = _swept(
            store,
            under_a_failed_rebuild,
            collectable=[("x", 2)],
            keep_superseded=0,
            min_idle_seconds=3600,
        )

        assert gone == {("x", 2), ("y", 2)}
        assert store.get_latest_version("x").version == 1

    def test_a_version_left_current_mid_sweep_holds_its_inputs(
        self, store, competitor, under_a_failed_rebuild, monkeypatch
    ):
        """Chosen as superseded, ``x@v=1`` is read before its claim: it stays, and is x's
        current value once ``x@v=2`` goes."""
        _read_after_choosing(monkeypatch, competitor, ("x", 1))

        store.garbage_collect(collectable=[("x", 2)], keep_superseded=0)
        monkeypatch.undo()

        assert store.get_latest_version("x").version == 1
        assert store.get_artifact("y", 1) is not None

    def test_the_version_left_current_is_the_one_still_there_when_its_batch_begins(
        self, store, competitor, monkeypatch
    ):
        """``x@v=3`` is x's current value under a failed rebuild, and ``x@v=2`` would be
        left current, until another process deletes it once the sweep has chosen: then
        it is ``x@v=1``, which read ``y@v=1``."""
        for provenance in ("y1", "y2"):
            _finished(store, "y", provenance)
        _finished(store, "x", "x1", input_versions={"vestigo://artifact/y@v=1": "y@v=1"})
        _finished(store, "x", "x2")
        _finished(store, "x", "x3")
        store.fail_artifact("x", store.create_artifact("x", "x4"))
        _used_ago(store, "x", 86400)
        _used_ago(store, "y", 86400)
        for version in (1, 2):
            _used_ago(store, "x", 60, version=version)
        _after_choosing(monkeypatch, lambda: competitor.delete_artifact("x", 2))

        store.garbage_collect(collectable=[("x", 3)], keep_superseded=0, min_idle_seconds=3600)
        monkeypatch.undo()

        assert store.get_latest_version("x").version == 1
        assert store.get_artifact("y", 1) is not None

    def test_a_cycle_of_requirements_through_an_id_s_versions_goes_whole(self, store):
        """``b@v=1`` requires ``a@v=1`` and ``a@v=2`` requires ``b@v=1``: one at a time,
        each claim saw another's edge or the gap rule, and nothing ever went."""
        _finished(store, "a", "a1")
        _finished(store, "b", "b1", requires=[("a", 1)])
        _finished(store, "a", "a2", requires=[("b", 1)])
        for artifact_id in ("a", "b"):
            _used_ago(store, artifact_id, 86400)
        keys = [("a", 1), ("a", 2), ("b", 1)]

        gone = _swept(store, keys, collectable=[("a", 2), ("b", 1)], keep_superseded=0)

        assert gone == set(keys)

    def test_a_collected_current_value_takes_no_keep_superseded_slot(self, store):
        """With ``x@v=3`` taken, ``x@v=2`` is the current value and ``x@v=1`` the one
        earlier version kept."""
        for provenance in ("x1", "x2", "x3"):
            _finished(store, "x", provenance)
        store.fail_artifact("x", store.create_artifact("x", "x4"))
        _used_ago(store, "x", 86400)

        gone = _swept(
            store, [("x", 1), ("x", 2), ("x", 3)], collectable=[("x", 3)], keep_superseded=1
        )

        assert gone == {("x", 3)}


class TestPointersLockTheirTarget(_Racing):
    """A delete between a pointer's state check and its write waits, so no pointer
    dangles (audit SL-4)."""

    @pytest.mark.parametrize("writer", sorted(_POINTER_WRITERS))
    def test_a_delete_in_between_is_refused(self, store, competitor, monkeypatch, writer):
        _finished(store, "d", "prov-d")
        audit = ArtifactStore._audit_in_connection
        outcome = []

        def delete_meanwhile(self, conn, **kwargs):
            if not outcome:
                try:
                    outcome.append(competitor.delete_artifact("d", 1))
                except competitor.dialect.operational_error as exc:
                    outcome.append(exc)
            return audit(self, conn, **kwargs)

        monkeypatch.setattr(ArtifactStore, "_audit_in_connection", delete_meanwhile)
        _POINTER_WRITERS[writer](store)
        monkeypatch.undo()

        assert isinstance(outcome[0], competitor.dialect.operational_error), outcome
        assert store.get_artifact("d", 1) is not None

    def test_a_name_on_a_version_gone_after_the_lock_is_not_found(self, store, monkeypatch):
        """The names foreign key has the last word; it reads as the writers' error."""
        monkeypatch.setattr(
            ArtifactStore,
            "_lock_target",
            lambda self, conn, *args, **kwargs: {"state": "ready", "tenant": ""},
        )

        with pytest.raises(ArtifactNotFoundError):
            store.set_name("n", "nowhere", 1)


class TestASameIdRaceIsARefresh:
    """Two builds of one id and computation racing: the newer wins, as a refresh does
    (audit SL-6)."""

    def test_the_newer_version_wins_the_integrity_branch(self, backend_store, monkeypatch):
        store = backend_store
        v1 = store.create_artifact("a", "prov-4")
        v2 = store.create_artifact("a", "prov-4")
        store.write_blob("a", v1, _ipc_bytes(1))
        store.write_blob("a", v2, _ipc_bytes(2))
        store.finalize_artifact("a", v1, "{}", None, 10)
        find = store.find_by_provenance
        calls = []

        def stale_once(*args, **kwargs):
            calls.append(True)
            return None if len(calls) == 1 else find(*args, **kwargs)

        monkeypatch.setattr(store, "find_by_provenance", stale_once)
        result = store.finalize_artifact("a", v2, "{}", None, 10)
        monkeypatch.undo()

        assert len(calls) == 2
        assert (result.version, result.state) == (v2, "ready")
        older = _row(store, "a", v1)
        assert (older["state"], older["superseded_by"]) == ("superseded", None)
        assert store.read_blob("a", v2) == _ipc_bytes(2)
        assert store.find_by_provenance("prov-4").version == v2


class TestCleanupFailedSparesAHold:
    def test_a_held_failed_version_stays_until_released(self, backend_store):
        """A hold is a promise someone was given (audit SR-C)."""
        store = backend_store
        version = store.create_artifact("b", "prov-b")
        store.retain("b", version, kind="pin", holder="review")
        store.fail_artifact("b", version)

        assert store.cleanup_failed(max_age_seconds=-10) == 0
        assert store.get_artifact("b", version).state == "failed"
        assert len(store.retention_roots("b", version)) == 1
        assert store.release("b", version, kind="pin", holder="review")
        assert store.cleanup_failed(max_age_seconds=-10) == 1


class TestRootsAreEachTenants:
    def test_two_tenants_hold_one_shared_version_under_one_holder(self, backend_store):
        """Each tenant lists and releases its own root (audit SR-D)."""
        store = backend_store
        version = _finished(store, "shared", "prov-shared")

        store.retain("shared", version, kind="pin", holder="review", tenant="a")
        claimed = store.retain("shared", version, kind="pin", holder="review", tenant="b")

        assert claimed["tenant"] == "b"
        assert [r["tenant"] for r in store.retention_roots("shared", version, tenant="b")] == ["b"]
        assert store.release("shared", version, kind="pin", holder="review", tenant="b")
        assert [r["tenant"] for r in store.retention_roots("shared", version)] == ["a"]


class TestImportOverALocalFailure:
    """A result arriving for a version that failed here fills it in (audit SL-1)."""

    def test_a_result_fills_a_failed_row_in(self, backend_store):
        store = backend_store
        version = store.create_artifact("cell-out", "prov-1", _OCTETS)
        store.write_blob("cell-out", version, b"partial")
        store.fail_artifact("cell-out", version)

        landed = store.import_artifact(_record("cell-out", version, "prov-1"), b"good bytes")

        assert (landed.version, landed.written) == (version, True)
        assert store.get_artifact("cell-out", version).state == "ready"
        assert store.find_by_provenance("prov-1").version == version
        assert store.read_blob("cell-out", version) == b"good bytes"
        assert not store.blob_store.blob_exists("cell-out", version), "the failed run's bytes"
        assert store.cleanup_failed(max_age_seconds=-10) == 0
        assert store.read_blob("cell-out", version) == b"good bytes"
        assert store.verify_artifacts() == []

    def test_a_build_in_progress_is_a_conflict_to_retry(self, backend_store):
        store = backend_store
        version = store.create_artifact("cell-out", "prov-1", _OCTETS)

        with pytest.raises(ArtifactImportInProgress):
            store.import_artifact(_record("cell-out", version, "prov-1"), b"good bytes")

        assert store.get_artifact("cell-out", version).state == "building"
        assert not store.blob_exists("cell-out", version)

    def test_a_failed_record_leaves_a_failed_row_as_it_is(self, backend_store):
        store = backend_store
        version = store.create_artifact("cell-out", "prov-1", _OCTETS)
        store.fail_artifact("cell-out", version)

        landed = store.import_artifact(_record("cell-out", version, "prov-1", "failed"), None)

        assert not landed.written
        assert store.get_artifact("cell-out", version).state == "failed"


class TestImportWithoutBytes:
    """A result without bytes would be served as a cache hit (audit SL-2)."""

    def test_a_result_without_bytes_is_refused(self, backend_store):
        store = backend_store
        with pytest.raises(ValueError, match="carries no bytes"):
            store.import_artifact(_record("ghost", 1, "prov-g"), None)

        assert store.get_artifact("ghost", 1) is None
        assert store.find_by_provenance("prov-g") is None

    def test_a_result_already_here_needs_none(self, backend_store):
        store = backend_store
        version = _finished(store, "here", "prov-h", b"x", transform_spec=_OCTETS)

        landed = store.import_artifact(_record("here", version, "prov-h"), None)

        assert (landed.id, landed.version, landed.written) == ("here", version, False)

    def test_a_row_here_without_bytes_is_refused_too(self, backend_store):
        store = backend_store
        version = store.create_artifact("hollow", "prov-x", _OCTETS)
        store.write_blob("hollow", version, b"bytes")
        store.finalize_artifact("hollow", version, "{}", None, 0)
        store.blob_store.delete_blob("hollow", version)  # lost since

        with pytest.raises(ValueError, match="has none either"):
            store.import_artifact(_record("hollow", version, "prov-x"), None)

    def test_a_failed_record_needs_none(self, backend_store):
        store = backend_store

        landed = store.import_artifact(_record("bad", 1, "prov-b", "failed"), None)

        assert landed.written
        assert store.get_artifact("bad", 1).state == "failed"


class TestImportChecksWhatItStores:
    """Only the import path writes a state and ``input_versions`` as given (audit SL-8)."""

    @pytest.mark.parametrize("state", ["bogus", "building"])
    def test_a_state_no_stored_version_arrives_in_is_refused(self, store, state):
        with pytest.raises(ValueError, match="cannot import a version in state"):
            store.import_artifact(_record("s", 1, "prov-s", state), b"b")

        assert store.get_artifact("s", 1) is None

    @pytest.mark.parametrize("text", ["not json", "[1, 2]", "NaN"])
    def test_input_versions_must_be_a_json_object(self, store, text):
        with pytest.raises(ValueError, match="input_versions"):
            store.import_artifact(_record("bad", 1, "prov-b", input_versions=text), b"b")

        assert store.list_name_reads() == []

    def test_input_versions_are_stored_as_the_store_writes_them(self, store):
        store.import_artifact(_record("ok", 1, "prov-o", input_versions='{ "a" : "b@v=1" }'), b"b")

        assert store.get_artifact("ok", 1).input_versions == json.dumps({"a": "b@v=1"})


class TestPromotionIsNotARelease:
    def test_a_promoted_checkpoint_output_is_neither_output_nor_collectable(self, store):
        """The promote is no part of the release its source came from (audit SL-3)."""
        builds = BuildStore(store.db_path, dialect=store.dialect)
        releases = ReleaseStore(store, builds)
        parent = hashlib.sha256(b"train").hexdigest()
        target = store.create_artifact(
            "final-b1", f"{parent}-final", _OCTETS, computation_key=parent, minted=True
        )
        builds.create_build("b1", "final-b1", target, executor_ref="train@v1")
        assert builds.open_attempt("b1", "a1", writable_until=4e9, lease_owner="r1")
        bundles = []
        for _ in range(2):
            release = releases.prepare("b1", "a1", "checkpoint")
            artifact_id = f"model-{release.sequence}"
            data = b"weights" + bytes([release.sequence])
            version = store.create_artifact(
                artifact_id,
                checkpoint_output_key(parent, "b1", release.sequence, "model"),
                _OCTETS,
                computation_key=parent,
                minted=True,
                release_id=release.release_id,
            )
            store.write_blob(artifact_id, version, data)
            staged = StagedVersion(
                artifact_id, version, "{}", None, len(data), hashlib.sha256(data).hexdigest()
            )
            bundles.append(releases.accept(release.release_id, [staged], []))

        promoted = store.promote_version("model-1", 1)

        assert (promoted.version, promoted.release_id) == (2, None)
        first = bundles[0].release.release_id
        assert [(o.id, o.version) for o in releases.bundle(first).outputs] == [("model-1", 1)]
        assert ("model-1", 2) not in releases.collectable_checkpoints(keep=1)


class TestASourceIsHeldWhileItsCopyStreams:
    """A promotion's bytes stream after its row commits: a sweep then must spare the source."""

    @staticmethod
    def _during_copy(store, monkeypatch, step):
        """Run *step* once the copy's row has committed, before its bytes are written."""
        open_writer = store.blob_store.open_blob_writer

        def opened(blob_id, version):
            step()
            return open_writer(blob_id, version)

        monkeypatch.setattr(store.blob_store, "open_blob_writer", opened)

    def test_a_sweep_mid_copy_spares_the_source(self, backend_store, monkeypatch):
        store = backend_store
        old = _finished(store, "art", "prov-old", b"old bytes")
        _finished(store, "art", "prov-new", b"new bytes")
        swept = []
        self._during_copy(
            store, monkeypatch, lambda: swept.append(store.garbage_collect(max_idle_days=0))
        )

        promoted = store.promote_version("art", old)

        assert swept and store.get_artifact("art", old) is not None
        assert store.read_blob("art", promoted.version) == b"old bytes"

    def test_the_copy_holds_its_source_no_longer_once_it_lands(self, backend_store):
        store = backend_store
        old = _finished(store, "art", "prov-old", b"old bytes")
        _finished(store, "art", "prov-new", b"new bytes")
        promoted = store.promote_version("art", old)

        store.garbage_collect(max_idle_days=0)

        assert store.get_artifact("art", old) is None
        assert store.read_blob("art", promoted.version) == b"old bytes"

    def test_a_failed_copy_holds_its_source_no_longer(self, backend_store, monkeypatch):
        store = backend_store
        old = _finished(store, "art", "prov-old", b"old bytes")
        _finished(store, "art", "prov-new", b"new bytes")

        def broken():
            raise OSError("the disk filled up")

        self._during_copy(store, monkeypatch, broken)
        with pytest.raises(OSError, match="disk filled"):
            store.promote_version("art", old)
        monkeypatch.undo()

        store.garbage_collect(max_idle_days=0)

        assert store.get_artifact("art", old) is None


class TestAReadThroughAPointer:
    def test_both_uses_are_noted_after_every_read(self, store):
        """The note turns SQLite's busy handler off for what follows (audit SL-9)."""
        _finished(store, "c1", "dup")
        _finished(store, "p1", "dup")
        _idle_everything(store)
        statements: list[str] = []
        connect = store._get_connection

        def traced():
            conn = connect()
            conn.set_trace_callback(statements.append)
            return conn

        store._get_connection = traced
        assert store.read_blob("p1", 1) == _ipc_bytes(1)

        after = statements[statements.index("PRAGMA busy_timeout = 0") + 1 :]
        assert after and not any(s.lstrip().upper().startswith("SELECT") for s in after), after
        assert _row(store, "p1", 1)["last_used_at"] > 0
        assert _row(store, "c1", 1)["last_used_at"] > 0


class TestAnObjectStoreStagesBesideTheLedger:
    """A remote store's streamed writes stage under the artifact dir, where the sweep looks."""

    def test_an_unset_staging_dir_is_the_artifact_dirs(self, tmp_path):
        blobs = S3BlobStore(bucket="b", anonymous=True)
        ArtifactStore(tmp_path, blob_store=blobs)
        assert blobs.staging_dir == tmp_path / "staging"

    def test_a_given_staging_dir_is_kept(self, tmp_path):
        blobs = S3BlobStore(bucket="b", anonymous=True, staging_dir=tmp_path / "elsewhere")
        ArtifactStore(tmp_path, blob_store=blobs)
        assert blobs.staging_dir == tmp_path / "elsewhere"


class TestTheStoreSingleton:
    """One store per process, and a reset releases it (audit SL-10)."""

    def test_another_directory_is_refused(self, tmp_path):
        first = get_artifact_store(tmp_path / "a")

        assert get_artifact_store(tmp_path / "a") is first
        with pytest.raises(ValueError, match="singleton is open at"):
            get_artifact_store(tmp_path / "b")
        assert get_artifact_store() is first

    def test_a_reset_closes_the_store(self, tmp_path, monkeypatch):
        held = get_artifact_store(tmp_path / "a")
        closed = []
        monkeypatch.setattr(held, "close", lambda: closed.append(True))

        reset_artifact_store()

        assert closed == [True]
        assert get_artifact_store() is None


class TestTenantScopedLifecycleWrites:
    """Another tenant's version reads as missing to these writers (audit SL-11)."""

    @pytest.mark.parametrize("call", ["fail_artifact", "retire_ready", "record_use"])
    def test_another_tenants_version_is_not_found(self, store, call):
        if call == "fail_artifact":
            version = store.create_artifact("theirs", "prov-t", tenant="b")
        else:
            version = _finished(store, "theirs", "prov-t", tenant="b")
        _idle_everything(store)
        before = tuple(_row(store, "theirs", version))
        act = getattr(store, call)

        with pytest.raises(ArtifactNotFoundError):
            act("theirs", version, tenant="a")
        with pytest.raises(ArtifactNotFoundError):
            act("missing", 1, tenant="b")

        assert tuple(_row(store, "theirs", version)) == before
        act("theirs", version, tenant="b")
        assert tuple(_row(store, "theirs", version)) != before


def _arrow_ids(values: list[int]) -> bytes:
    """An Arrow IPC stream of *values*; same length, same shape, same size."""
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, pa.schema([("id", pa.int64())])) as writer:
        writer.write_batch(pa.RecordBatch.from_pydict({"id": values}))
    return sink.getvalue().to_pybytes()


def _stored(store, artifact_id: str, data: bytes, **kwargs):
    version = store.create_artifact(artifact_id, f"prov-{artifact_id}")
    store.write_blob(artifact_id, version, data)
    return store.finalize_artifact(artifact_id, version, "{}", 3, len(data), **kwargs)


class TestContentDigests:
    """Every ready version records a digest of its bytes, so two stores compare outputs."""

    def test_finalize_records_the_digest_of_the_bytes(self, backend_store):
        data = _arrow_ids([1, 2, 3])

        assert _stored(backend_store, "a", data).content_sha256 == hashlib.sha256(data).hexdigest()

    def test_finalize_and_set_name_records_it_too(self, backend_store):
        data = _arrow_ids([4, 5, 6])
        backend_store.create_artifact("n", "prov-n")
        backend_store.write_blob("n", 1, data)

        finalized = backend_store.finalize_and_set_name("n", 1, "{}", 3, len(data), name="n")

        assert finalized.content_sha256 == hashlib.sha256(data).hexdigest()

    def test_a_caller_holding_the_bytes_is_believed(self, backend_store, monkeypatch):
        data = _arrow_ids([1, 2, 3])
        declared = hashlib.sha256(data).hexdigest()
        monkeypatch.setattr(backend_store, "blob_digest", lambda *_a: pytest.fail("read again"))

        assert _stored(backend_store, "a", data, content_sha256=declared).content_sha256 == declared

    def test_a_caller_holding_the_bytes_is_believed_when_naming(self, backend_store, monkeypatch):
        data = _arrow_ids([1, 2, 3])
        declared = hashlib.sha256(data).hexdigest()
        backend_store.create_artifact("m", "prov-m")
        backend_store.write_blob("m", 1, data)
        monkeypatch.setattr(backend_store, "blob_digest", lambda *_a: pytest.fail("read again"))

        finalized = backend_store.finalize_and_set_name(
            "m", 1, "{}", 3, len(data), name="m", content_sha256=declared
        )

        assert finalized.content_sha256 == declared

    def test_two_stores_agree_on_the_same_bytes(self, tmp_path):
        data = _arrow_ids([1, 2, 3])
        with closing(ArtifactStore(tmp_path / "here")) as here:
            with closing(ArtifactStore(tmp_path / "there")) as there:
                mine, theirs = _stored(here, "a", data), _stored(there, "a", data)

        # Both unrecorded would be equal too, and say nothing.
        assert mine.content_sha256 == theirs.content_sha256 == hashlib.sha256(data).hexdigest()

    def test_results_of_the_same_shape_digest_differently(self, tmp_path):
        with closing(ArtifactStore(tmp_path / "mine")) as here:
            with closing(ArtifactStore(tmp_path / "yours")) as there:
                mine = _stored(here, "a", _arrow_ids([1, 2, 3]))
                yours = _stored(there, "a", _arrow_ids([1, 2, 4]))

        assert (mine.byte_size, mine.row_count) == (yours.byte_size, yours.row_count)
        assert mine.content_sha256 != yours.content_sha256

    def test_verify_catches_an_edit_that_keeps_the_shape(self, backend_store):
        # It still parses and counts right, so only the digest catches it.
        _stored(backend_store, "a", _arrow_ids([1, 2, 3]))
        backend_store.write_blob("a", 1, _arrow_ids([1, 2, 4]))

        assert [f["problem"] for f in backend_store.verify_artifacts()] == ["digest_mismatch"]

    def test_verify_takes_a_row_with_no_digest_for_one_from_before_digests(self, backend_store):
        _stored(backend_store, "a", _arrow_ids([1, 2, 3]))
        conn = backend_store._get_connection()
        try:
            conn.execute("UPDATE artifact_versions SET content_sha256 = NULL")
            conn.commit()
        finally:
            conn.close()

        assert backend_store.verify_artifacts() == []

    def test_a_publication_carries_the_versions_own_digest(self, backend_store, monkeypatch):
        stored = _stored(backend_store, "a", _arrow_ids([1, 2, 3]))
        # A publication that hashed again would take this instead of the row's.
        monkeypatch.setattr(backend_store, "_streamed_digest", lambda *_a, **_k: "f" * 64)

        publication = backend_store.publish_artifact("a", 1)

        assert publication.content_sha256 == stored.content_sha256


class TestVerifyStreams:
    def test_a_blob_no_validator_reads_is_hashed_as_a_stream(self, store, monkeypatch):
        """Read whole, a large blob is a large allocation per version (audit SR-G)."""
        version = _finished(store, "plain", "prov-p", b"plain" * 10_000, transform_spec=_OCTETS)

        def whole(*args, **kwargs):
            raise AssertionError("read whole")

        monkeypatch.setattr(store.blob_store, "read_blob", whole)

        assert store.verify_artifacts() == []
        store.blob_store.write_blob("plain", version, b"changed")
        assert [f["problem"] for f in store.verify_artifacts()] == ["digest_mismatch"]

    def test_a_spec_that_does_not_parse_does_not_end_the_check(self, store):
        """An imported spec is stored verbatim, and NaN is not JSON (audit G-1)."""
        nan_spec = '{"executor": "x@v1", "inputs": [], "params": {"w": NaN}}'
        odd = replace(_record("odd", 1, "prov-odd"), transform_spec=nan_spec)
        store.import_artifact(odd, _ipc_bytes(2))
        store.create_artifact("ghost", "prov-ghost")
        store.write_blob("ghost", 1, b"bytes")
        store.finalize_artifact("ghost", 1, "{}", None, 10)
        store.blob_store.delete_blob("ghost", 1)  # lost since

        findings = store.verify_artifacts()

        assert [(f["artifact_id"], f["problem"]) for f in findings] == [("ghost", "missing_blob")]


class TestUnaddressableIds:
    """An id no artifact URI can name has no lineage (audit G-5)."""

    @pytest.mark.parametrize("artifact_id", ["", "a@v=1"])
    def test_create_refuses_it(self, store, artifact_id):
        with pytest.raises(ValueError):
            store.create_artifact(artifact_id, "prov")

        assert store.stats()["total_versions"] == 0

    @pytest.mark.parametrize("artifact_id", ["", "a@v=1"])
    def test_import_refuses_it(self, store, artifact_id):
        with pytest.raises(ValueError):
            store.import_artifact(_record(artifact_id, 1, "prov"), b"b")

        assert store.stats()["total_versions"] == 0

    def test_an_id_holding_another_at_is_a_consumers(self, store):
        """A loop step or a fan-out variant is ``<id>@iter=3``; its edges still resolve."""
        version = store.create_artifact("x@iter=3", "prov")

        assert store.get_artifact("x@iter=3", version) is not None
        uri = uris.artifact_uri("x@iter=3", version)
        assert uris.parse_artifact_uri(uri) == ("x@iter=3", version)
        assert store.import_artifact(_record("y@variant=a", 1, "other"), b"b").ref == (
            "y@variant=a@v=1"
        )


def test_no_artifact_id_takes_a_lock_key_of_the_ledger_s_own(tmp_path, monkeypatch):
    """An id spelling one (``__gc__``) took, on Postgres, the lock its writer already
    held, the sweep's shared, and two such writers deadlocked (audit B4)."""
    keys: list[str] = []
    for method in ("begin_write", "share_write"):
        original = getattr(SqliteDialect, method)

        def recording(self, conn, key, original=original):
            keys.append(key)
            return original(self, conn, key)

        monkeypatch.setattr(SqliteDialect, method, recording)
    store = ArtifactStore(tmp_path / "ledger")
    builds = BuildStore(store.db_path, dialect=store.dialect)
    try:
        create_tables(store.dialect, "consumer_table", "CREATE TABLE consumer_table (x INTEGER)")
        version = store.create_artifact("model", "prov")
        store.write_blob("model", version, b"bytes")
        store.finalize_artifact("model", version, "{}", None, 5)
        store.set_alias("m", "prod", "model", version)
        source = tmp_path / "upload"
        source.write_bytes(b"bytes")
        digest = hashlib.sha256(b"bytes").hexdigest()
        store.stage_import_blob(None, digest, source, 5)
        store.release_staged_import(None, digest)
        store.garbage_collect(max_idle_days=0)
    finally:
        builds.close()
        store.close()

    own = {key for key in keys if key != "model"}
    assert own, "no key of the ledger's own was taken"
    for key in own:
        with pytest.raises(ValueError):
            reject_unsafe_artifact_id(key)


def test_a_publication_id_is_64_hex_digits_and_nothing_after():
    """``$`` matched before a final newline, so such a string was taken as a stored id
    and looked up unhashed."""
    token = "a" * 64 + "\n"

    assert publication_key(token) == publication_id(token)


@pytest.mark.parametrize("version", ["²", "٣", "007"])
def test_a_lineage_version_in_other_digits_names_no_ancestor(version):
    """``isdigit`` takes both: ``int`` refused the first, raising in every sweep's
    reachability read, and read the second as a version the store never wrote."""
    assert _ancestor_of(uris.artifact_uri("x", 1), f"x@v={version}") is None


class TestSetDefinitionsCount:
    def test_the_count_is_of_the_versions_recorded(self, store):
        """A pair skipped (missing, or already set) is not counted (audit G-9)."""
        node = store.graph.put_batch([NodeSpec("test/cell", b"x")])[0]
        store.create_artifact("out", "prov-1")

        assert store.set_definitions({("out", 1): node, ("missing", 1): node}) == 1
        assert store.set_definitions({("out", 1): node}) == 0


class TestAVersionNumberIsNeverHandedOutTwice:
    """A requirer's edge, a review and a blob key name id@v=N: a rebuild after a delete
    gets a number of its own."""

    @staticmethod
    def _ready(store, artifact_id, provenance, data=b"bytes") -> int:
        version = store.create_artifact(artifact_id, provenance)
        store.write_blob(artifact_id, version, data)
        store.finalize_artifact(artifact_id, version, "{}", row_count=0, byte_size=len(data))
        return version

    def test_a_rebuild_after_the_top_version_is_deleted_is_numbered_past_it(self, backend_store):
        store = backend_store
        self._ready(store, "x", "prov-1")
        top = self._ready(store, "x", "prov-2")
        requirer = store.create_artifact("y", "prov-y", requires=[("x", top)])
        assert store.delete_artifact("x", top)

        rebuilt = self._ready(store, "x", "prov-3", b"other bytes")

        assert rebuilt == top + 1
        assert store.get_artifact("x", top) is None
        assert not store.requirements_met(store.get_artifact("y", requirer))

    def test_a_rebuild_after_an_id_s_only_version_is_deleted_is_not_v1(self, backend_store):
        store = backend_store
        only = self._ready(store, "x", "prov-1")
        assert store.delete_artifact("x", only)

        assert store.create_artifact("x", "prov-2") == only + 1

    def test_a_rebuild_after_cleanup_takes_every_failed_version_is_not_v1(self, backend_store):
        store = backend_store
        store.fail_artifact("x", store.create_artifact("x", "prov-1"))
        store.fail_artifact("x", store.create_artifact("x", "prov-2"))
        assert store.cleanup_failed(max_age_seconds=-1) == 2

        assert store.create_artifact("x", "prov-3") == 3

    def test_a_rebuild_after_a_sweep_takes_the_whole_id_is_not_v1(self, backend_store):
        store = backend_store
        self._ready(store, "loose", "prov-1")
        assert store.garbage_collect(max_idle_days=0, collect_latest=True)["deleted_count"] == 1
        assert store.get_artifact("loose", 1) is None

        assert store.create_artifact("loose", "prov-2") == 2

    def test_a_delete_below_the_top_leaves_the_numbering_alone(self, backend_store):
        """Against numbering from the high water alone, which hands out the top again."""
        store = backend_store
        low = self._ready(store, "x", "prov-1")
        self._ready(store, "x", "prov-2")
        assert store.delete_artifact("x", low)

        assert store.create_artifact("x", "prov-3") == 3

    @pytest.mark.parametrize("namer", ["name", "requirer"])
    def test_an_upgraded_store_numbers_past_the_versions_it_still_names(self, tmp_path, namer):
        """A delete from before the high water: an audit row or an edge names it."""
        store = ArtifactStore(tmp_path / "s")
        self._ready(store, "x", "prov-1")
        named = self._ready(store, "x", "prov-2")
        if namer == "name":
            store.set_name("m", "x", named)
        else:
            store.create_artifact("y", "prov-y", requires=[("x", named)])
        assert store.delete_artifact("x", named)
        conn = sqlite3.connect(store.db_path)
        conn.execute("DROP TABLE artifact_high_water")
        conn.execute("DELETE FROM schema_version WHERE version >= 22")
        conn.commit()
        conn.close()
        store.close()

        reopened = ArtifactStore(tmp_path / "s")
        try:
            assert reopened.create_artifact("x", "prov-3") == named + 1
        finally:
            reopened.close()

    def test_an_import_keeps_its_version_below_the_high_water(self, backend_store):
        store = backend_store
        first = self._ready(store, "x", "prov-1")
        record = store.get_artifact("x", first)
        self._ready(store, "x", "prov-2")
        assert store.delete_artifact("x", 2)
        assert store.delete_artifact("x", first)

        landed = store.import_artifact(record, b"bytes")

        assert (landed.id, landed.version) == ("x", first)
        assert store.create_artifact("x", "prov-3") == 3


class TestADeletedBuildsChildren:
    def test_its_console_goes_and_its_attempts_stay_for_the_attempt_sweep(
        self, backend_store, tmp_path
    ):
        """An attempt row is the only record of bytes an unpromoted attempt wrote (BR-5)."""
        store = backend_store
        builds = BuildStore(tmp_path / "builds.sqlite", dialect=store.dialect)
        version = store.create_artifact("built", "prov-built")
        builds.create_build("build-1", "built", version, "exec@v1")
        assert builds.start_build("build-1")
        assert builds.append_console_chunk("build-1", "stdout", 0, "hello")
        builds.record_attempt("build-1", "built", version, "att-1", writable_until=0)

        assert store.delete_artifact("built", version)

        assert builds.get_build("build-1") is None
        conn = store._get_connection()
        try:
            chunks = conn.execute(
                "SELECT COUNT(*) AS n FROM build_console_chunks WHERE build_id = 'build-1'"
            ).fetchone()["n"]
        finally:
            conn.close()
        assert chunks == 0
        assert [a[:4] for a in builds.settled_attempts()] == [
            ("build-1", "built", version, "att-1")
        ]


class TestEachStagingHasItsOwnBytes:
    """Each upload has a blob key of its own: ending a staging never takes bytes a later
    one holds, and nothing an upload writes outlives every row naming it."""

    T0 = 1_000_000.0
    LATER = T0 + IMPORT_STAGING_TTL_SECONDS + 1

    @staticmethod
    def _source(tmp_path, data: bytes):
        source = tmp_path / hashlib.sha256(data).hexdigest()
        source.write_bytes(data)
        return source, hashlib.sha256(data).hexdigest()

    @staticmethod
    def _read(store, digest) -> bytes | None:
        reader = store.open_staged_import("acme", digest)
        if reader is None:
            return None
        with reader:
            return reader.read()

    @staticmethod
    def _rows(store, digest) -> int:
        conn = store._get_connection()
        try:
            return conn.execute(
                "SELECT COUNT(*) AS n FROM import_staging WHERE content_sha256 = ?", (digest,)
            ).fetchone()["n"]
        finally:
            conn.close()

    @staticmethod
    def _recording_publishes(store, monkeypatch) -> list:
        publish = store.blob_store.publish_blob_from_path
        published = []

        def recording(blob_id, version, path):
            published.append((blob_id, version))
            publish(blob_id, version, path)

        monkeypatch.setattr(store.blob_store, "publish_blob_from_path", recording)
        return published

    @staticmethod
    def _before_first_staged_delete(store, monkeypatch, act) -> list:
        """Run *act* once, just before the first staged bytes are deleted."""
        delete = store.blob_store.delete_blob
        acted = []

        def act_then_delete(blob_id, version):
            if blob_id.startswith("import-staging-") and not acted:
                acted.append(True)
                act()
            return delete(blob_id, version)

        monkeypatch.setattr(store.blob_store, "delete_blob", act_then_delete)
        return acted

    @staticmethod
    def _unreachable(blob_id, version):
        raise ConnectionError("the object store is unreachable")

    def test_a_retried_upload_joins_the_staging_and_leaves_no_copy(
        self, backend_store, monkeypatch, tmp_path
    ):
        """The held bytes stay, which an import may be reading; one release ends it."""
        store = backend_store
        source, digest = self._source(tmp_path, b"payload")
        published = self._recording_publishes(store, monkeypatch)
        store.stage_import_blob("acme", digest, source, 7, now=self.T0)
        store.stage_import_blob("acme", digest, source, 7, now=self.T0 + 1)

        first, second = published
        assert first != second
        assert store.blob_store.blob_exists(*first)
        assert not store.blob_store.blob_exists(*second)
        assert self._rows(store, digest) == 1
        store.release_staged_import("acme", digest)
        assert self._read(store, digest) is None
        assert not store.blob_store.blob_exists(*first)
        assert self._rows(store, digest) == 0

    def test_an_upload_the_drop_took_meanwhile_raises_and_leaves_no_bytes(
        self, backend_store, monkeypatch, tmp_path
    ):
        """One that outlasted the TTL: its client is told, rather than answered 201."""
        store = backend_store
        source, digest = self._source(tmp_path, b"payload")
        other, other_digest = self._source(tmp_path, b"other")
        publish = store.blob_store.publish_blob_from_path
        published = []

        def swept_before_landing(blob_id, version, path):
            if not published:
                published.append((blob_id, version))
                store.stage_import_blob("acme", other_digest, other, 5, now=self.LATER)
            publish(blob_id, version, path)

        monkeypatch.setattr(store.blob_store, "publish_blob_from_path", swept_before_landing)
        with pytest.raises(ImportStagingLost):
            store.stage_import_blob("acme", digest, source, 7, now=self.T0)

        assert not store.blob_store.blob_exists(*published[0])
        assert self._rows(store, digest) == 0
        assert self._read(store, other_digest) == b"other"

    def test_a_lost_upload_whose_bytes_fail_to_go_leaves_them_for_the_next_drop(
        self, backend_store, monkeypatch, tmp_path
    ):
        store = backend_store
        source, digest = self._source(tmp_path, b"payload")
        other, other_digest = self._source(tmp_path, b"other")
        publish = store.blob_store.publish_blob_from_path
        published = []

        def swept_before_landing(blob_id, version, path):
            if not published:
                published.append((blob_id, version))
                store.stage_import_blob("acme", other_digest, other, 5, now=self.LATER)
                # The object store goes away once the drop is done.
                monkeypatch.setattr(store.blob_store, "delete_blob", self._unreachable)
            publish(blob_id, version, path)

        monkeypatch.setattr(store.blob_store, "publish_blob_from_path", swept_before_landing)
        with pytest.raises(ConnectionError):
            store.stage_import_blob("acme", digest, source, 7, now=self.T0)
        monkeypatch.undo()
        assert store.blob_store.blob_exists(*published[0])

        store.stage_import_blob("acme", other_digest, other, 5, now=self.LATER + 1)

        assert not store.blob_store.blob_exists(*published[0])
        assert self._rows(store, digest) == 0

    def test_an_upload_whose_row_a_drop_is_ending_is_lost_not_ready(
        self, backend_store, monkeypatch, tmp_path
    ):
        """The drop took the row out of reach and could not delete its bytes yet: the
        upload must not make the row ready again."""
        store = backend_store
        source, digest = self._source(tmp_path, b"payload")
        other, other_digest = self._source(tmp_path, b"other")
        publish = store.blob_store.publish_blob_from_path
        delete = store.blob_store.delete_blob

        def swept_before_landing(blob_id, version, path):
            if blob_id.endswith(tuple("0123456789abcdef")) and digest in blob_id:
                store.blob_store.delete_blob = self._unreachable
                store.stage_import_blob("acme", other_digest, other, 5, now=self.LATER)
                store.blob_store.delete_blob = delete
            publish(blob_id, version, path)

        monkeypatch.setattr(store.blob_store, "publish_blob_from_path", swept_before_landing)
        with pytest.raises(ImportStagingLost):
            store.stage_import_blob("acme", digest, source, 7, now=self.T0)
        monkeypatch.undo()

        assert self._read(store, digest) is None
        store.stage_import_blob("acme", other_digest, other, 5, now=self.LATER + 1)
        assert self._rows(store, digest) == 0

    def test_a_restage_repairs_a_staging_whose_bytes_are_gone(
        self, backend_store, monkeypatch, tmp_path
    ):
        store = backend_store
        source, digest = self._source(tmp_path, b"payload")
        published = self._recording_publishes(store, monkeypatch)
        store.stage_import_blob("acme", digest, source, 7, now=self.T0)
        store.blob_store.delete_blob(*published[0])  # a lifecycle rule, an operator
        assert self._read(store, digest) is None

        store.stage_import_blob("acme", digest, source, 7, now=self.T0 + 1)

        assert self._read(store, digest) == b"payload"
        assert self._rows(store, digest) == 1

    def test_an_upload_during_a_release_keeps_its_bytes(self, backend_store, monkeypatch, tmp_path):
        store = backend_store
        source, digest = self._source(tmp_path, b"payload")
        store.stage_import_blob("acme", digest, source, 7, now=self.T0)
        acted = self._before_first_staged_delete(
            store,
            monkeypatch,
            lambda: store.stage_import_blob("acme", digest, source, 7, now=self.T0 + 1),
        )

        store.release_staged_import("acme", digest)

        assert acted
        assert self._read(store, digest) == b"payload"

    def test_an_upload_as_the_sweep_drops_a_stale_staging_keeps_its_bytes(
        self, backend_store, monkeypatch, tmp_path
    ):
        store = backend_store
        source, digest = self._source(tmp_path, b"payload")
        store.stage_import_blob("acme", digest, source, 7, now=self.T0)
        acted = self._before_first_staged_delete(
            store,
            monkeypatch,
            lambda: store.stage_import_blob("acme", digest, source, 7, now=self.LATER),
        )
        other, other_digest = self._source(tmp_path, b"other")

        store.stage_import_blob("acme", other_digest, other, 5, now=self.LATER)

        assert acted
        assert self._read(store, digest) == b"payload"
        assert self._rows(store, digest) == 1

    def test_a_released_staging_is_out_of_reach_before_its_bytes_go(
        self, backend_store, monkeypatch, tmp_path
    ):
        store = backend_store
        source, digest = self._source(tmp_path, b"payload")
        store.stage_import_blob("acme", digest, source, 7, now=self.T0)
        seen = []
        self._before_first_staged_delete(
            store, monkeypatch, lambda: seen.append(store.open_staged_import("acme", digest))
        )

        store.release_staged_import("acme", digest)

        assert seen == [None]

    def test_an_upload_that_dies_is_dropped_with_the_stale_stagings(
        self, backend_store, monkeypatch, tmp_path
    ):
        store = backend_store
        source, digest = self._source(tmp_path, b"payload")
        publish = store.blob_store.publish_blob_from_path
        written = []

        def dies_after_writing(blob_id, version, path):
            publish(blob_id, version, path)
            written.append((blob_id, version))
            raise ConnectionError("the connection dropped")

        monkeypatch.setattr(store.blob_store, "publish_blob_from_path", dies_after_writing)
        with pytest.raises(ConnectionError):
            store.stage_import_blob("acme", digest, source, 7, now=self.T0)
        monkeypatch.undo()
        assert self._read(store, digest) is None

        other, other_digest = self._source(tmp_path, b"other")
        store.stage_import_blob("acme", other_digest, other, 5, now=self.LATER)

        (upload,) = written
        assert not store.blob_store.blob_exists(*upload)
        assert self._rows(store, digest) == 0

    def test_a_release_whose_bytes_fail_to_go_leaves_them_for_the_stale_drop(
        self, backend_store, monkeypatch, tmp_path
    ):
        store = backend_store
        source, digest = self._source(tmp_path, b"payload")
        published = self._recording_publishes(store, monkeypatch)
        store.stage_import_blob("acme", digest, source, 7, now=self.T0)
        monkeypatch.setattr(store.blob_store, "delete_blob", self._unreachable)

        with pytest.raises(ConnectionError):
            store.release_staged_import("acme", digest)
        monkeypatch.undo()
        assert self._read(store, digest) is None

        other, other_digest = self._source(tmp_path, b"other")
        store.stage_import_blob("acme", other_digest, other, 5, now=self.LATER)
        assert not store.blob_store.blob_exists(*published[0])
        assert self._rows(store, digest) == 0

    def test_a_stale_staging_whose_bytes_fail_to_go_stays_for_the_next_sweep(
        self, backend_store, monkeypatch, tmp_path, caplog
    ):
        """And the upload whose staging swept it still stages."""
        store = backend_store
        source, digest = self._source(tmp_path, b"payload")
        store.stage_import_blob("acme", digest, source, 7, now=self.T0)
        other, other_digest = self._source(tmp_path, b"other")
        monkeypatch.setattr(store.blob_store, "delete_blob", self._unreachable)

        store.stage_import_blob("acme", other_digest, other, 5, now=self.LATER)
        monkeypatch.undo()

        assert "could not drop a staging" in caplog.text
        assert self._read(store, other_digest) == b"other"
        assert self._rows(store, digest) == 1
        store.stage_import_blob("acme", other_digest, other, 5, now=self.LATER + 1)
        assert self._rows(store, digest) == 0

    def test_a_staging_from_before_tokens_reads_and_releases_the_shared_key(
        self, backend_store, tmp_path
    ):
        store = backend_store
        source, digest = self._source(tmp_path, b"payload")
        # The key every staging of the digest had then.
        tenant_key = hashlib.sha256(b"acme").hexdigest()[:16]
        shared = (f"import-staging-{tenant_key}-{digest}", 0)
        store.blob_store.publish_blob_from_path(*shared, source)
        conn = store._get_connection()
        try:
            conn.execute(
                "INSERT INTO import_staging (tenant, content_sha256, byte_size, staged_at) "
                "VALUES (?, ?, ?, ?)",
                ("acme", digest, 7, time.time()),
            )
            conn.commit()
        finally:
            conn.close()

        assert self._read(store, digest) == b"payload"
        store.release_staged_import("acme", digest)
        assert self._read(store, digest) is None
        assert not store.blob_store.blob_exists(*shared)


class TestDeferredAdopt:
    """An adopt that defers its fsyncs, and the sync that makes the attempt's blob durable."""

    @pytest.fixture
    def store(self, backend_store):
        return backend_store

    def test_the_sync_flushes_the_attempt_s_blob_the_adopt_placed(
        self, store, tmp_path, monkeypatch
    ):
        version = store.create_artifact("deferred", "prov-d")
        source = tmp_path / "prepared"
        source.write_bytes(_ipc_bytes(3))
        inode = source.stat().st_ino
        attempt = "cd" * 8
        synced: list[tuple[bool, int]] = []
        real_fsync = os.fsync

        def recording_fsync(fd):
            info = os.fstat(fd)
            synced.append((stat.S_ISDIR(info.st_mode), info.st_ino))
            real_fsync(fd)

        monkeypatch.setattr(os, "fsync", recording_fsync)

        store.adopt_blob_file("deferred", version, source, attempt=attempt, durable=False)
        assert synced == []
        store.sync_blob("deferred", version, attempt=attempt)

        blobs_dir = store.blob_store.blobs_dir
        if sys.platform == "win32":
            assert synced == [(False, inode)]  # directories cannot be fsynced there
        else:
            assert synced == [(False, inode), (True, blobs_dir.stat().st_ino)]
        assert store.read_blob("deferred", version, attempt) == _ipc_bytes(3)
        assert store.read_blob("deferred", version) is None

    @staticmethod
    def _record_syncs(store, monkeypatch) -> list[tuple[str, int, str]]:
        """Each blob sync from here on, with its version's state at that moment."""
        synced: list[tuple[str, int, str]] = []
        real_sync = store.blob_store.sync_blobs

        def recording_sync(keys):
            for blob_id, version in keys:
                artifact_id = blob_id.split("~")[0]
                synced.append((blob_id, version, store.get_artifact(artifact_id, version).state))
            return real_sync(keys)

        monkeypatch.setattr(store.blob_store, "sync_blobs", recording_sync)
        return synced

    def test_a_finalize_syncs_the_bytes_before_the_row_is_ready(self, store, tmp_path, monkeypatch):
        """Whether or not the caller synced: a ready row must outlive a power loss."""
        version = store.create_artifact("deferred", "prov-d")
        source = tmp_path / "prepared"
        source.write_bytes(_ipc_bytes(3))
        attempt = "cd" * 8
        store.adopt_blob_file("deferred", version, source, attempt=attempt, durable=False)
        synced = self._record_syncs(store, monkeypatch)

        store.finalize_artifact("deferred", version, "{}", 3, 100, blob_attempt=attempt)

        assert synced == [(f"deferred~{attempt}", version, "building")]
        assert store.get_artifact("deferred", version).state == "ready"

    def test_a_finalize_together_syncs_every_output_before_any_is_ready(
        self, store, tmp_path, monkeypatch
    ):
        staged = []
        for name in ("left", "right"):
            version = store.create_artifact(name, f"prov-{name}")
            source = tmp_path / name
            source.write_bytes(_ipc_bytes(2))
            store.adopt_blob_file(name, version, source, durable=False)
            staged.append(StagedVersion(name, version, "{}", 2, 100, "digest"))
        synced = self._record_syncs(store, monkeypatch)

        store.finalize_canonical_together(staged)

        assert synced == [("left", 1, "building"), ("right", 1, "building")]
        assert {store.get_artifact(s.artifact_id, s.version).state for s in staged} == {"ready"}

    def test_a_finalize_whose_bytes_went_before_the_sync_is_refused(self, store, monkeypatch):
        version = store.create_artifact("deferred", "prov-d")
        store.write_blob("deferred", version, _ipc_bytes(3))

        monkeypatch.setattr(store.blob_store, "sync_blobs", lambda keys: list(keys))
        with pytest.raises(ValueError, match="has no bytes stored"):
            store.finalize_artifact("deferred", version, "{}", 3, 100, content_sha256="d")

        assert store.get_artifact("deferred", version).state == "building"

    def test_a_finalize_together_whose_bytes_went_before_the_sync_makes_none_ready(
        self, store, monkeypatch
    ):
        staged = []
        for name in ("left", "right"):
            version = store.create_artifact(name, f"prov-{name}")
            store.write_blob(name, version, _ipc_bytes(2))
            staged.append(StagedVersion(name, version, "{}", 2, 100, "digest"))
        monkeypatch.setattr(store.blob_store, "sync_blobs", lambda keys: list(keys)[1:])

        with pytest.raises(ValueError, match="right@v=1 has no bytes stored"):
            store.finalize_canonical_together(staged)

        assert {store.get_artifact(s.artifact_id, s.version).state for s in staged} == {"building"}

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows fsyncs only a writable file")
    @pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anyway")
    def test_a_blob_only_readable_is_still_finalized(self, store):
        """The flush needs no more access than the byte check before it did."""
        version = store.create_artifact("deferred", "prov-d")
        store.write_blob("deferred", version, _ipc_bytes(3))
        blob = store.blob_store._blob_path("deferred", version)
        blob.chmod(0o400)

        store.finalize_artifact("deferred", version, "{}", 3, 100)

        assert store.get_artifact("deferred", version).state == "ready"


class TestPublicCallablesTheSuiteMissed:
    """Callables nothing else in the suite runs (audit TP-3)."""

    def test_staging_drops_this_tenants_stale_stagings_only(self, store, tmp_path):
        def stage(tenant, data, now):
            source = tmp_path / f"{tenant}-{data.decode()}"
            source.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            store.stage_import_blob(tenant, digest, source, len(data), now=now)
            return digest

        old = stage("t", b"old", 1000.0)
        theirs = stage("u", b"theirs", 1000.0)
        new = stage("t", b"new", 1000.0 + IMPORT_STAGING_TTL_SECONDS + 1)

        assert store.open_staged_import("t", old) is None
        with store.open_staged_import("t", new) as reader:
            assert reader.read() == b"new"
        with store.open_staged_import("u", theirs) as reader:
            assert reader.read() == b"theirs"
        assert store.open_staged_import("t", theirs) is None

    def test_a_prepared_file_is_published_as_the_blob(self, store, tmp_path):
        version = store.create_artifact("filed", "prov-f")
        source = tmp_path / "prepared"
        source.write_bytes(_ipc_bytes(3))

        store.publish_blob_from_path("filed", version, source)

        assert store.read_blob("filed", version) == _ipc_bytes(3)

    def test_an_adopted_file_is_the_attempt_s_blob_and_is_gone(self, store, tmp_path):
        version = store.create_artifact("adopted", "prov-a")
        source = tmp_path / "prepared"
        source.write_bytes(_ipc_bytes(3))
        attempt = "ab" * 8

        store.adopt_blob_file("adopted", version, source, attempt=attempt)

        assert not source.exists()
        assert store.read_blob("adopted", version, attempt) == _ipc_bytes(3)
        assert store.read_blob("adopted", version) is None

    def test_a_revoked_publication_lets_the_version_go(self, store):
        version = _finished(store, "pub", "prov-pub")
        publication = store.publish_artifact("pub", version)
        with pytest.raises(ValueError, match="is published"):
            store.delete_artifact("pub", version)

        assert store.revoke_publication(publication.token)
        assert not store.revoke_publication(publication.token)
        assert store.list_publications() == []
        assert store.delete_artifact("pub", version)

    def test_tag_and_name_lookups_by_version(self, store):
        version = _finished(store, "tagged", "prov-tag")
        store.set_tag("tagged", version, "stage", "prod")
        store.set_name("best", "tagged", version)

        assert store.list_artifacts_with_tag_key("stage") == [("tagged", version, "prod")]
        assert store.list_artifacts_with_tag_key("other") == []
        assert store.get_name_for_artifact("tagged", version) == "best"
        assert store.get_name_for_artifact("tagged", version + 1) is None


class TestTheEventFeed:
    """``read_events``: what changed, oldest first, for a follower that would otherwise diff."""

    def test_publish_withdraw_and_registry_moves_each_append_one_event(self, backend_store):
        store = backend_store
        _make_ready_artifact(store, "fig", "prov-fig")
        store.set_name("paper/fig", "fig", 1)
        publication = store.publish_artifact("fig", 1, published_by="ana")
        store.set_tag("fig", 1, "reviewed", "yes")
        assert store.revoke_publication(publication.token, actor="ben")

        events = store.read_events()

        assert [e["action"] for e in events] == ["name_set", "publish", "tag_set", "withdraw"]
        assert [e["seq"] for e in events] == sorted(e["seq"] for e in events)
        publish, withdraw = events[1], events[3]
        assert (publish["artifact_id"], publish["to_version"]) == ("fig", 1)
        # The id, never the token: followers read the feed, not only the owner.
        assert (publish["key"], publish["value"], publish["actor"]) == (
            "token",
            publication.id,
            "ana",
        )
        assert (withdraw["value"], withdraw["actor"]) == (publication.id, "ben")

    def test_a_credit_change_is_an_event(self, backend_store):
        store = backend_store
        _make_ready_artifact(store, "fig", "prov-fig")
        publication = store.publish_artifact("fig", 1)
        store.update_publication_credits(
            publication.token, external_ids=[{"scheme": "doi", "value": "10.1/x"}], actor="ana"
        )

        credit = store.read_events()[-1]

        assert (credit["action"], credit["artifact_id"]) == ("credit", "fig")
        assert credit["to_version"] == 1
        assert (credit["key"], credit["value"], credit["actor"]) == ("token", publication.id, "ana")

    def test_a_credit_change_to_an_unknown_token_is_not_an_event(self, backend_store):
        assert backend_store.update_publication_credits("nope", authors=[]) is None
        assert backend_store.read_events() == []

    def test_what_changes_nothing_is_not_an_event(self, backend_store):
        """Publishing again returns the grant; revoking again fails. Neither is recorded."""
        store = backend_store
        _make_ready_artifact(store, "fig", "prov-fig")
        first = store.publish_artifact("fig", 1)
        assert store.publish_artifact("fig", 1).id == first.id
        assert store.revoke_publication(first.token)
        assert not store.revoke_publication(first.token)
        assert not store.revoke_publication("no-such-token")

        assert [e["action"] for e in store.read_events()] == ["publish", "withdraw"]

    def test_a_follower_paging_by_since_sees_each_event_once(self, backend_store):
        store = backend_store
        for index in range(5):
            _make_ready_artifact(store, f"a{index}", f"prov-a{index}")
            store.set_name(f"n/{index}", f"a{index}", 1)

        seen = []
        page = store.read_events(since=0, limit=2)
        while page:
            seen.extend(e["seq"] for e in page)
            # Something lands between two pages.
            if len(seen) == 2:
                _make_ready_artifact(store, "late", "prov-late")
                store.set_name("n/late", "late", 1)
            page = store.read_events(since=page[-1]["seq"], limit=2)

        assert len(seen) == len(set(seen)) == 6

    def test_a_tenant_reads_only_its_own(self, backend_store):
        store = backend_store
        for tenant in ("acme", "globex"):
            store.create_artifact(f"{tenant}-fig", f"prov-{tenant}", tenant=tenant)
            store.write_blob(f"{tenant}-fig", 1, _ipc_bytes(1))
            store.finalize_artifact(f"{tenant}-fig", 1, "{}", 1, 10)
            store.publish_artifact(f"{tenant}-fig", 1, tenant=tenant)

        assert [e["artifact_id"] for e in store.read_events(tenant="acme")] == ["acme-fig"]
        assert {e["tenant"] for e in store.read_events()} == {"acme", "globex"}


class TestProtectedAliasEvents:
    """A protected move is queued, then approved or rejected; each step is news."""

    @staticmethod
    def _champion(store, **kwargs):
        return [e for e in store.read_events(**kwargs) if e["alias"] == "champion"]

    def test_a_request_then_approval_appends_request_approval_and_move(self, backend_store):
        store = backend_store
        _make_ready_artifact(store, "old", "prov-old")
        _make_ready_artifact(store, "new", "prov-new")
        store.set_alias("team/model", "champion", "old", 1)
        store.request_alias_change(
            "team/model", "champion", "set", artifact_id="new", version=1, actor="ana"
        )
        store.approve_alias_change("team/model", "champion", actor="ben")

        events = self._champion(store)

        assert [(e["action"], e["actor"]) for e in events] == [
            ("alias_set", None),
            ("alias_request_set", "ana"),
            ("alias_approved", "ben"),
            ("alias_set", "ben"),
        ]
        request, approved, moved = events[1:]
        assert (request["artifact_id"], request["to_version"]) == ("new", 1)
        assert (approved["artifact_id"], approved["to_version"]) == ("new", 1)
        assert (moved["from_artifact_id"], moved["artifact_id"]) == ("old", "new")

    def test_a_request_then_rejection_appends_request_and_rejection_only(self, backend_store):
        store = backend_store
        _make_ready_artifact(store, "new", "prov-new")
        store.request_alias_change(
            "team/model", "champion", "set", artifact_id="new", version=1, actor="ana"
        )
        store.reject_alias_change("team/model", "champion", actor="ben")

        assert [
            (e["action"], e["actor"], e["artifact_id"], e["to_version"])
            for e in self._champion(store)
        ] == [("alias_request_set", "ana", "new", 1), ("alias_rejected", "ben", "new", 1)]
        assert store.resolve_alias("team/model", "champion") is None

    def test_an_approved_delete_appends_request_approval_and_delete(self, backend_store):
        store = backend_store
        _make_ready_artifact(store, "fig", "prov-fig")
        store.set_alias("team/model", "champion", "fig", 1)
        store.request_alias_change("team/model", "champion", "delete", actor="ana")
        store.approve_alias_change("team/model", "champion", actor="ben")

        events = self._champion(store)[1:]

        assert [(e["action"], e["actor"]) for e in events] == [
            ("alias_request_delete", "ana"),
            ("alias_approved", "ben"),
            ("alias_delete", "ben"),
        ]
        assert (events[-1]["from_artifact_id"], events[-1]["from_version"]) == ("fig", 1)

    def test_a_refused_or_empty_decision_is_not_an_event(self, backend_store):
        store = backend_store
        _make_ready_artifact(store, "fig", "prov-fig")
        _make_ready_artifact(store, "gone", "prov-gone")
        store.set_alias("team/model", "champion", "fig", 1)
        baseline = len(store.read_events())

        # Already the live pointer: nothing queued.
        assert not store.request_alias_change(
            "team/model", "champion", "set", artifact_id="fig", version=1, actor="ana"
        )
        with pytest.raises(ValueError, match="No pending change"):
            store.approve_alias_change("team/model", "champion", actor="ben")
        with pytest.raises(ValueError, match="No pending change"):
            store.reject_alias_change("team/model", "champion", actor="ben")
        assert len(store.read_events()) == baseline

        store.request_alias_change(
            "team/model", "champion", "set", artifact_id="gone", version=1, actor="ana"
        )
        queued = len(store.read_events())
        with pytest.raises(ValueError, match="Separation of duty"):
            store.approve_alias_change(
                "team/model", "champion", actor="ana", require_distinct_approver=True
            )
        with pytest.raises(ValueError, match="pending change"):
            store.delete_artifact("gone", 1)
        after_delete = len(store.read_events())

        assert queued == baseline + 1
        assert len(store.read_events()) == after_delete
        assert store.list_pending_changes()[0]["artifact_id"] == "gone"

    def test_a_tenant_follows_only_its_own_protected_moves(self, backend_store):
        store = backend_store
        for tenant in ("acme", "globex"):
            store.create_artifact(f"{tenant}-fig", f"prov-{tenant}", tenant=tenant)
            store.write_blob(f"{tenant}-fig", 1, _ipc_bytes(1))
            store.finalize_artifact(f"{tenant}-fig", 1, "{}", 1, 10)
            store.request_alias_change(
                "team/model",
                "champion",
                "set",
                artifact_id=f"{tenant}-fig",
                version=1,
                tenant=tenant,
                actor="ana",
            )
            store.approve_alias_change("team/model", "champion", tenant=tenant, actor="ben")

        acme = self._champion(store, tenant="acme")

        assert [e["action"] for e in acme] == ["alias_request_set", "alias_approved", "alias_set"]
        assert {e["artifact_id"] for e in acme} == {"acme-fig"}


_SHARED = _ipc_bytes(3)  # the suite's validator reads every ready blob


def _stored_once(store, artifact_id: str, provenance: str, data: bytes = _SHARED, **kwargs) -> int:
    """A version of *artifact_id* holding *data*, finalized; its number."""
    version = store.create_artifact(artifact_id, provenance, **kwargs)
    store.write_blob(artifact_id, version, data)
    store.finalize_artifact(artifact_id, version, "{}", None, len(data))
    return version


def _staged(store, artifact_id: str, provenance: str, data: bytes = _SHARED) -> StagedVersion:
    """A building version of *artifact_id* with *data* written, staged to finalize together."""
    version = store.create_artifact(artifact_id, provenance)
    store.write_blob(artifact_id, version, data)
    digest = hashlib.sha256(data).hexdigest()
    return StagedVersion(artifact_id, version, "{}", None, len(data), digest)


_DIGEST = hashlib.sha256(_SHARED).hexdigest()


def _building(store, artifact_id: str, provenance: str) -> int:
    """A version of *artifact_id* whose bytes are written but never finalized."""
    version = store.create_artifact(artifact_id, provenance)
    store.write_blob(artifact_id, version, _SHARED)
    return version


def _reads(store, artifact_id: str, version: int) -> tuple[str, str | None, str | None]:
    """The version's state, the canonical it was overtaken by, and the blob key it reads."""
    conn = store._get_connection()
    try:
        row = conn.execute(
            "SELECT state, superseded_by, blob_of FROM artifact_versions "
            "WHERE id = ? AND version = ?",
            (artifact_id, version),
        ).fetchone()
    finally:
        conn.close()
    return row["state"], row["superseded_by"], row["blob_of"]


def _own_blob(store, artifact_id: str, version: int) -> bool:
    """Whether bytes are stored under the version's plain key."""
    return store.blob_store.blob_exists(artifact_id, version)


def _same_size_other_bytes() -> bytes:
    """Valid Arrow IPC as long as ``_SHARED`` with other values: equal size, other digest."""
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, pa.schema([("id", pa.int64())])) as writer:
        writer.write_batch(pa.RecordBatch.from_pydict({"id": [2, 1, 0]}))
    other = sink.getvalue().to_pybytes()
    assert len(other) == len(_SHARED) and other != _SHARED
    return other


def _digestless(store) -> int:
    """A ready version of ``x`` whose row records no digest, as an old row may."""
    version = _stored_once(store, "x", "prov-x")
    conn = store._get_connection()
    try:
        conn.execute(
            "UPDATE artifact_versions SET content_sha256 = NULL WHERE id = ? AND version = ?",
            ("x", version),
        )
        conn.commit()
    finally:
        conn.close()
    return version


def _under_an_attempt(store) -> int:
    """A ready version of ``x`` whose bytes stay under its build attempt's key."""
    attempt = "a" * 32
    version = store.create_artifact("x", "prov-x")
    store.write_blob("x", version, _SHARED, attempt=attempt)
    store.finalize_artifact("x", version, "{}", None, len(_SHARED), blob_attempt=attempt)
    return version


class _Crash(BaseException):
    """A process dying where it is raised: nothing after it runs."""


class TestEqualBytesAreStoredOnce(_Racing):
    """A version made ready with bytes another version of its tenant stores reads them
    under that one's blob key (``blob_of``) and keeps no copy; otherwise it is a version
    like any other (strata#1831: a forced rerun or an aliased variable stored identical
    bytes twice)."""

    def test_a_forced_rerun_reads_the_first_run_s_bytes(self, store):
        _stored_once(store, "x", "prov-x")
        second = store.create_artifact("x", "prov-x")
        store.write_blob("x", second, _SHARED)

        result = store.finalize_artifact("x", second, "{}", None, len(_SHARED))

        assert (result.id, result.version, result.state) == ("x", 2, "ready")
        assert _reads(store, "x", 1) == ("superseded", None, None)
        assert _reads(store, "x", 2) == ("ready", None, "x@v=1")
        assert not _own_blob(store, "x", 2)
        assert store.read_blob("x", 2) == _SHARED
        assert store.blob_size("x", 2) == len(_SHARED)
        assert store.blob_exists("x", 2)
        assert store.stats()["total_bytes"] == len(_SHARED)
        assert store.get_usage()["total_bytes"] == len(_SHARED)
        assert store.garbage_collect(dry_run=True)["store_bytes"] == len(_SHARED)
        assert store.verify_artifacts() == []
        # A retry answers with the version itself.
        again = store.finalize_artifact("x", second, "{}", None, len(_SHARED))
        assert (again.id, again.version) == ("x", 2)

    def test_a_rerun_that_copies_the_stored_bytes_keeps_one_copy(self, store):
        """A writer that hashed its output and found it stored copies the stored bytes in
        place of writing its own: linked, then shared like any equal bytes (strata#1876)."""
        _stored_once(store, "x", "prov-x")
        second = store.create_artifact("x", "prov-x")

        assert store.copy_blob("x", 1, "x", second, _DIGEST)
        store.finalize_artifact("x", second, "{}", None, len(_SHARED), content_sha256=_DIGEST)

        assert _reads(store, "x", 2) == ("ready", None, "x@v=1")
        assert not _own_blob(store, "x", 2)
        assert store.read_blob("x", 2) == _SHARED
        assert store.blob_store._blob_path("x", 1).stat().st_nlink == 1
        assert store.stats()["total_bytes"] == len(_SHARED)
        assert store.verify_artifacts() == []

    def test_a_copy_reads_where_the_source_keeps_its_bytes(self, store):
        """The source's own key may hold nothing: it reads another's bytes (blob_of)."""
        _stored_once(store, "x", "prov-x")
        _stored_once(store, "x", "prov-x")
        assert _reads(store, "x", 2) == ("ready", None, "x@v=1")
        third = store.create_artifact("y", "prov-y")

        assert store.copy_blob("x", 2, "y", third, _DIGEST)

        assert store.blob_store.read_blob("y", third) == _SHARED

    def test_a_copy_of_a_version_whose_bytes_are_gone_writes_nothing(self, store):
        _stored_once(store, "x", "prov-x")
        store.blob_store.delete_blob("x", 1)
        version = store.create_artifact("y", "prov-y")

        assert not store.copy_blob("x", 1, "y", version, _DIGEST)

        assert not _own_blob(store, "y", version)

    @pytest.mark.parametrize(
        "source",
        [
            pytest.param(lambda store: (_stored_once(store, "x", "prov-x"), "0" * 64), id="digest"),
            pytest.param(
                lambda store: (_stored_once(store, "x", "prov-x", tenant="other"), _DIGEST),
                id="tenant",
            ),
            pytest.param(
                lambda store: (_building(store, "x", "prov-x"), _DIGEST), id="not-a-result"
            ),
            pytest.param(lambda store: (_digestless(store), None), id="no-digest"),
            pytest.param(lambda store: (_under_an_attempt(store), _DIGEST), id="attempt-key"),
        ],
    )
    def test_a_copy_is_only_of_the_bytes_the_writer_found(self, store, source):
        """Another digest, another tenant's version, bytes no finalize checked, a version
        recording no digest, or bytes under a key a build's upload URL may still write."""
        version, digest = source(store)
        target = store.create_artifact("y", "prov-y")

        assert not store.copy_blob("x", version, "y", target, digest)

        assert not _own_blob(store, "y", target)

    def test_a_copy_never_overwrites_a_version_s_bytes(self, store):
        """Only a building version takes bytes: a ready one's are immutable."""
        _stored_once(store, "x", "prov-x")
        other = _same_size_other_bytes()
        _stored_once(store, "y", "prov-y", data=other)

        assert not store.copy_blob("x", 1, "y", 1, _DIGEST)

        assert store.read_blob("y", 1) == other

    def test_a_copy_of_bytes_changed_since_their_record_is_removed(self, store):
        """The source's digest is its writer's word: the bytes copied are hashed."""
        _stored_once(store, "x", "prov-x")
        store.blob_store.write_blob("x", 1, _same_size_other_bytes())
        target = store.create_artifact("y", "prov-y")

        assert not store.copy_blob("x", 1, "y", target, _DIGEST)

        assert not _own_blob(store, "y", target)

    @pytest.mark.parametrize("together", [False, True], ids=["finalize", "together"])
    def test_a_holder_whose_bytes_are_gone_is_not_read_and_the_copy_stays(self, store, together):
        """Sharing on the record alone dropped the only good copy (audit S1)."""
        _stored_once(store, "h", "prov-h")
        store.blob_store.delete_blob("h", 1)
        staged = _staged(store, "good", "prov-good")

        if together:
            store.finalize_canonical_together([staged])
        else:
            store.finalize_artifact("good", 1, "{}", None, len(_SHARED))

        assert _reads(store, "good", 1) == ("ready", None, None)
        assert store.read_blob("good", 1) == _SHARED

    def test_a_holder_whose_bytes_differ_from_its_digest_is_not_read(self, store):
        """A holder's recorded digest is its writer's word (audit S2, S3)."""
        liar = store.create_artifact("liar", "prov-liar")
        store.write_blob("liar", liar, _same_size_other_bytes())
        digest = hashlib.sha256(_SHARED).hexdigest()
        store.finalize_artifact("liar", liar, "{}", None, len(_SHARED), content_sha256=digest)
        staged = _staged(store, "honest", "prov-honest")

        store.finalize_canonical_together([staged])

        assert _reads(store, "honest", 1) == ("ready", None, None)
        assert store.read_blob("honest", 1) == _SHARED
        assert store.read_blob("liar", 1) == _same_size_other_bytes()

    def test_an_output_whose_bytes_differ_from_its_digest_reads_no_other_s(self, store):
        """A wrong digest names another version's bytes: they are not served in place of
        the output's own, which a verify then reports as before (audit S2)."""
        _stored_once(store, "h", "prov-h")
        version = store.create_artifact("out", "prov-out")
        store.write_blob("out", version, _same_size_other_bytes())
        digest = hashlib.sha256(_SHARED).hexdigest()

        store.finalize_artifact("out", version, "{}", None, len(_SHARED), content_sha256=digest)

        assert _reads(store, "out", 1) == ("ready", None, None)
        assert store.read_blob("out", 1) == _same_size_other_bytes()
        assert [f["problem"] for f in store.verify_artifacts()] == ["digest_mismatch"]

    def test_an_output_with_nothing_equal_reads_no_bytes_to_share(self, store, monkeypatch):
        """Only a match is hashed: a finalize given its digest reads nothing more."""
        _stored_once(store, "h", "prov-h")
        version = store.create_artifact("other", "prov-other")
        store.write_blob("other", version, _same_size_other_bytes())
        digest = hashlib.sha256(_same_size_other_bytes()).hexdigest()
        hashed = []
        streamed = ArtifactStore._streamed_digest

        def counting(self, blob_id, blob_version):
            hashed.append((blob_id, blob_version))
            return streamed(self, blob_id, blob_version)

        monkeypatch.setattr(ArtifactStore, "_streamed_digest", counting)
        store.finalize_artifact("other", version, "{}", None, len(_SHARED), content_sha256=digest)

        assert hashed == []
        assert _reads(store, "other", 1) == ("ready", None, None)

    @pytest.mark.parametrize("fenced", [False, True])
    def test_a_retry_under_one_attempt_answers_once_the_first_shared_its_bytes(
        self, store, monkeypatch, fenced
    ):
        """The first request shares and drops the attempt's bytes; the second, past its
        first look, finds them gone and answers as a retry (audit S4), through the fence
        when it has one: its lease is still live."""
        _stored_once(store, "h", "prov-h")
        version = store.create_artifact("v", "prov-v")
        attempt = "ab" * 8
        store.write_blob(attempt_blob_id("v", attempt), version, _SHARED)
        exists = store.blob_store.blob_exists
        first = []

        def first_finalizes_meanwhile(blob_id, blob_version):
            if not first:
                first.append(
                    store.finalize_artifact(
                        "v", version, "{}", None, len(_SHARED), blob_attempt=attempt
                    )
                )
            return exists(blob_id, blob_version)

        monkeypatch.setattr(store.blob_store, "blob_exists", first_finalizes_meanwhile)
        digest = hashlib.sha256(_SHARED).hexdigest()
        retried = store.finalize_artifact(
            "v",
            version,
            "{}",
            None,
            len(_SHARED),
            content_sha256=digest,
            blob_attempt=attempt,
            fence=(lambda conn, artifact_id, version: True) if fenced else None,
        )

        assert first[0].state == "ready"
        assert (retried.id, retried.version, retried.state) == ("v", 1, "ready")
        assert store.read_blob("v", 1) == _SHARED

    def test_a_holder_whose_bytes_cannot_be_read_leaves_the_finalize_its_own(
        self, store, monkeypatch
    ):
        """Another version's bytes failing to read (permissions, an archived object) is
        no reason to fail this one: it keeps its own copy."""
        _stored_once(store, "h", "prov-h")
        streamed = store._streamed_digest

        def unreadable_holder(blob_id, version):
            if blob_id == "h":
                raise PermissionError("access denied")
            return streamed(blob_id, version)

        monkeypatch.setattr(store, "_streamed_digest", unreadable_holder)
        _stored_once(store, "x", "prov-x")

        assert _reads(store, "x", 1) == ("ready", None, None)
        assert store.read_blob("x", 1) == _SHARED

    def test_outputs_finalized_together_share_equal_bytes(self, store):
        staged = [_staged(store, artifact_id, f"prov-{artifact_id}") for artifact_id in "ab"]

        store.finalize_canonical_together(staged[::-1])

        # The later reads the earlier's, whatever the caller's order; never each other's.
        assert _reads(store, "a", 1) == ("ready", None, None)
        assert _reads(store, "b", 1) == ("ready", None, "a@v=1")
        assert _own_blob(store, "a", 1) != _own_blob(store, "b", 1)
        assert store.read_blob("a", 1) == store.read_blob("b", 1) == _SHARED
        assert store.stats()["total_bytes"] == len(_SHARED)
        assert store.verify_artifacts() == []

    def test_a_version_staged_twice_is_refused(self, store):
        """Else it would read its own bytes and delete them (review finding 5)."""
        staged = _staged(store, "a", "prov-a")

        with pytest.raises(ValueError, match="staged twice"):
            store.finalize_canonical_together([staged, staged])

        assert _reads(store, "a", 1) == ("building", None, None)
        assert _own_blob(store, "a", 1)

    def test_a_version_of_another_tenant_or_other_bytes_is_never_read(self, store):
        _stored_once(store, "acme", "prov-acme", tenant="acme")
        _stored_once(store, "globex", "prov-globex", tenant="globex")
        _stored_once(store, "minted", "prov-minted", data=_ipc_bytes(4), minted=True)
        _stored_once(store, "fresh", "prov-fresh", data=_ipc_bytes(4))
        # The same digest claimed for another size, as a caller vouching for it might.
        digest = hashlib.sha256(_SHARED).hexdigest()
        sized = store.create_artifact("sized", "prov-sized", tenant="acme")
        store.write_blob("sized", sized, _SHARED + b"!")
        store.finalize_artifact("sized", sized, "{}", None, len(_SHARED) + 1, digest)
        # No digest: nothing to match on, in one call or a later one.
        blank = [_staged(store, artifact_id, f"prov-{artifact_id}") for artifact_id in ("b1", "b2")]
        store.finalize_canonical_together([replace(item, content_sha256="") for item in blank])
        for artifact_id in ("c1", "c2"):
            item = _staged(store, artifact_id, f"prov-{artifact_id}")
            store.finalize_artifact(artifact_id, 1, "{}", None, item.byte_size, content_sha256="")

        for artifact_id in ("acme", "globex", "minted", "fresh", "sized", "b1", "b2", "c1", "c2"):
            assert _reads(store, artifact_id, 1)[2] is None, artifact_id
            assert _own_blob(store, artifact_id, 1), artifact_id

    def test_a_row_with_no_recorded_digest_is_never_read(self, store):
        _stored_once(store, "legacy", "prov-legacy")
        conn = store._get_connection()
        try:
            conn.execute("UPDATE artifact_versions SET content_sha256 = NULL")
            conn.commit()
        finally:
            conn.close()

        _stored_once(store, "fresh", "prov-fresh")

        assert _reads(store, "fresh", 1)[2] is None
        assert _own_blob(store, "fresh", 1)

    def test_the_key_outlives_the_version_that_stored_it(self, store):
        """No chain: a third version reads the first's key once the first is gone, and the
        bytes go with the last version reading them."""
        _stored_once(store, "x", "prov-x")
        _stored_once(store, "x", "prov-x")
        assert store.delete_artifact("x", 1)
        assert _own_blob(store, "x", 1)
        assert store.read_blob("x", 2) == _SHARED

        _stored_once(store, "y", "prov-y")
        assert _reads(store, "y", 1)[2] == "x@v=1"

        assert store.delete_artifact("x", 2)
        assert store.read_blob("y", 1) == _SHARED
        assert store.verify_artifacts() == []
        assert store.delete_artifact("y", 1)
        assert not _own_blob(store, "x", 1)

    def test_a_duplicate_of_a_version_reading_another_s_bytes_reads_them_too(self, store):
        _stored_once(store, "a", "prov-a")
        _stored_once(store, "b", "prov-b")
        assert _reads(store, "b", 1)[2] == "a@v=1"
        duplicate = store.create_artifact("c", "prov-b")
        store.write_blob("c", duplicate, _SHARED)

        overtaken = store.finalize_artifact("c", duplicate, "{}", None, len(_SHARED))

        assert (overtaken.id, overtaken.version) == ("b", 1)
        assert _reads(store, "c", 1) == ("superseded", "b@v=1", None)
        assert store.read_blob("c", 1) == _SHARED
        again = store.finalize_artifact("c", duplicate, "{}", None, len(_SHARED))
        assert (again.id, again.version) == ("b", 1)
        # Its canonical's delete copies it the bytes, read under the key it read them by.
        assert store.delete_artifact("b", 1)
        assert store.read_blob("c", 1) == _SHARED
        assert store.read_blob("a", 1) == _SHARED
        assert store.verify_artifacts() == []

    def test_a_retry_names_the_version_itself_not_one_with_its_bytes(self, store):
        """Sharing bytes is not being overtaken (review finding 3)."""
        _stored_once(store, "x", "prov-p")
        store.retire_ready("x", 1)
        version = store.create_artifact("y", "prov-p")
        store.write_blob("y", version, _SHARED)
        store.finalize_artifact("y", version, "{}", None, len(_SHARED))
        assert _reads(store, "y", version) == ("ready", None, "x@v=1")
        store.retire_ready("y", version)

        again = store.finalize_and_set_name("y", version, "{}", None, len(_SHARED), name="n")

        assert (again.id, again.version) == ("y", version)
        resolved = store.resolve_name("n")
        assert (resolved.id, resolved.version) == ("y", version)

    def test_an_overtaken_version_still_names_its_canonical(self, store):
        _stored_once(store, "x", "prov-p")
        _stored_once(store, "x", "prov-p")
        version = store.create_artifact("y", "prov-p")
        store.write_blob("y", version, _SHARED)

        first = store.finalize_artifact("y", version, "{}", None, len(_SHARED))
        again = store.finalize_and_set_name("y", version, "{}", None, len(_SHARED), name="n")

        assert (first.id, first.version) == (again.id, again.version) == ("x", 2)
        resolved = store.resolve_name("n")
        assert (resolved.id, resolved.version) == ("x", 2)

    def test_reading_the_bytes_keeps_nothing_else_of_their_first_version(self, store):
        """A version reading another's bytes holds neither it nor its inputs (review
        finding 2), and its reads are its own uses."""
        up = _stored_once(store, "up", "prov-up-1", _ipc_bytes(5))
        reads_up = {f"vestigo://artifact/up@v={up}": f"up@v={up}"}
        _stored_once(store, "down", "prov-down-1", input_versions=reads_up)
        _stored_once(store, "up", "prov-up-2", _ipc_bytes(6))
        reads_up2 = {"vestigo://artifact/up@v=2": "up@v=2"}
        _stored_once(store, "down", "prov-down-2", _ipc_bytes(7), input_versions=reads_up2)
        _stored_once(store, "z", "prov-z")  # down@v=1's bytes
        assert _reads(store, "z", 1)[2] == "down@v=1"
        _idle_everything(store)
        assert store.read_blob("z", 1) == _SHARED

        store.garbage_collect(keep_superseded=0, min_idle_seconds=3600)

        assert store.get_artifact("down", 1) is None
        assert store.get_artifact("up", 1) is None
        assert store.read_blob("z", 1) == _SHARED
        assert store.verify_artifacts() == []

    def test_a_sweep_takes_no_version_its_policy_did_not_choose(self, store):
        """An idle version whose bytes a recently used one reads goes alone, its bytes
        staying for the reader (review finding 4)."""
        _stored_once(store, "x", "prov-p")
        store.retire_ready("x", 1)
        _stored_once(store, "x", "prov-x2", _ipc_bytes(4))
        _stored_once(store, "y", "prov-p")
        _stored_once(store, "y", "prov-y2", _ipc_bytes(5))
        assert _reads(store, "y", 1) == ("ready", None, "x@v=1")
        _used_ago(store, "x", 10 * 86400, version=1)

        result = store.garbage_collect(max_idle_days=1)

        assert result["deleted_count"] == 1
        assert result["deleted_bytes"] == 0  # y@v=1 still reads them
        assert store.get_artifact("x", 1) is None
        assert store.read_blob("y", 1) == _SHARED
        assert store.verify_artifacts() == []

    def test_a_sweep_frees_a_key_with_its_last_reader(self, store):
        _stored_once(store, "x", "prov-x")
        _stored_once(store, "x", "prov-x")
        _stored_once(store, "x", "prov-x3", _ipc_bytes(4))
        _idle_everything(store)

        planned = store.garbage_collect(max_idle_days=0, dry_run=True)
        result = store.garbage_collect(max_idle_days=0)

        assert planned["deleted_bytes"] == result["deleted_bytes"] == len(_SHARED)
        assert result["deleted_count"] == 2
        assert not _own_blob(store, "x", 1)
        assert store.verify_artifacts() == []

    def test_the_byte_cap_skips_a_version_whose_bytes_stay(self, store):
        """The cap counts a key freed only with every version reading it: one whose
        reader stays frees nothing, so the sweep goes on to one that does (review
        finding 6)."""
        _stored_once(store, "a", "prov-a")
        _stored_once(store, "a", "prov-a")  # a@v=2, current, reads a@v=1's bytes
        _stored_once(store, "b", "prov-b1", _ipc_bytes(4))
        _stored_once(store, "b", "prov-b2", _ipc_bytes(5))
        _used_ago(store, "a", 300, version=1)
        _used_ago(store, "b", 200, version=1)
        sizes = len(_SHARED) + len(_ipc_bytes(4)) + len(_ipc_bytes(5))
        assert store.stats()["total_bytes"] == sizes

        result = store.garbage_collect(max_bytes=sizes - 1)

        assert {v for v in (1, 2) if store.get_artifact("a", v)} == {1, 2}
        assert store.get_artifact("b", 1) is None
        assert result["deleted_bytes"] == len(_ipc_bytes(4))
        assert store.stats()["total_bytes"] == sizes - len(_ipc_bytes(4))

    def test_the_byte_cap_evicts_a_key_s_readers_together(self, store):
        _stored_once(store, "a", "prov-a")
        _stored_once(store, "a", "prov-a")
        _stored_once(store, "a", "prov-a3", _ipc_bytes(4))
        _used_ago(store, "a", 300, version=1)
        _used_ago(store, "a", 200, version=2)

        result = store.garbage_collect(max_bytes=len(_ipc_bytes(4)) + 1)

        assert [v for v in (1, 2, 3) if store.get_artifact("a", v)] == [3]
        assert result["deleted_bytes"] == len(_SHARED)
        assert not _own_blob(store, "a", 1)

    def test_the_byte_cap_keeps_a_key_a_version_made_since_reads(
        self, store, competitor, monkeypatch
    ):
        """A version made ready after the selection reads the key the cap takes: taking
        its other readers frees nothing (audit S5)."""
        _stored_once(store, "h", "prov-h")
        _stored_once(store, "r1", "prov-r1")
        _idle_everything(store)
        shared_keys = ArtifactStore._shared_keys

        def then_a_new_reader(conn):
            seen = shared_keys(conn)
            if store.get_artifact("r2", 1) is None:
                _stored_once(competitor, "r2", "prov-r2")
            return seen

        monkeypatch.setattr(ArtifactStore, "_shared_keys", staticmethod(then_a_new_reader))
        result = store.garbage_collect(max_bytes=len(_SHARED) // 2, collect_latest=True)

        assert result["deleted_count"] == 0
        assert [a for a in ("h", "r1", "r2") if store.get_artifact(a, 1)] == ["h", "r1", "r2"]

    def test_the_byte_cap_keeps_a_reader_whose_key_s_owner_was_pinned_since(
        self, store, competitor, monkeypatch
    ):
        """The owner stays for its pin, so evicting its reader frees nothing."""
        _stored_once(store, "h", "prov-h")
        _stored_once(store, "r1", "prov-r1")
        _idle_everything(store)
        order = store_module._deletion_order

        def then_a_pin(*args, **kwargs):
            competitor.retain("h", 1, kind="pin", holder="review")
            return order(*args, **kwargs)

        monkeypatch.setattr(store_module, "_deletion_order", then_a_pin)
        result = store.garbage_collect(max_bytes=len(_SHARED) // 2, collect_latest=True)

        assert result["deleted_count"] == 0
        assert [a for a in ("h", "r1") if store.get_artifact(a, 1)] == ["h", "r1"]

    def test_the_byte_cap_counts_a_shared_key_once(self, store):
        """Evicting a key's two readers frees its bytes once, so the sweep goes on."""
        _stored_once(store, "a", "prov-a")
        _stored_once(store, "a", "prov-a")
        _stored_once(store, "a", "prov-a3", _ipc_bytes(5))
        _stored_once(store, "b", "prov-b1", _ipc_bytes(4))
        _stored_once(store, "b", "prov-b2", _ipc_bytes(6))
        _used_ago(store, "a", 300, version=1)
        _used_ago(store, "a", 200, version=2)
        _used_ago(store, "b", 100, version=1)
        shared, rest = len(_SHARED), len(_ipc_bytes(4)) + len(_ipc_bytes(5)) + len(_ipc_bytes(6))
        # 80% of the cap lies between the store less the key once and less it twice.
        cap = math.ceil((rest - shared // 2) / 0.8)
        assert rest - shared < int(cap * 0.8) < rest < shared + rest

        store.garbage_collect(max_bytes=cap)

        assert [v for v in (1, 2, 3) if store.get_artifact("a", v)] == [3]
        assert store.get_artifact("b", 1) is None

    def test_a_count_by_prefix_counts_a_key_once(self, store):
        _stored_once(store, "hidden", "prov-hidden")
        _stored_once(store, "shown", "prov-shown")

        assert store.stats(exclude_id_prefix="hidden")["total_bytes"] == len(_SHARED)
        assert store.stats(exclude_id_prefix="shown")["total_bytes"] == len(_SHARED)
        assert store.stats()["total_bytes"] == len(_SHARED)

    @pytest.mark.parametrize("together", [False, True], ids=["finalize", "together"])
    def test_a_delete_of_the_last_holder_waits_while_a_version_comes_to_read_it(
        self, store, competitor, monkeypatch, together
    ):
        _stored_once(store, "a", "prov-a")
        refused = []
        lock = ArtifactStore._lock_sharing

        def delete_meanwhile(self, conn, holder, key):
            locked = lock(self, conn, holder, key)
            try:
                competitor.delete_artifact(*holder)
            except competitor.dialect.operational_error as exc:
                refused.append(exc)
            return locked

        monkeypatch.setattr(ArtifactStore, "_lock_sharing", delete_meanwhile)
        staged = _staged(store, "b", "prov-b")
        if together:
            store.finalize_canonical_together([staged])
        else:
            store.finalize_artifact("b", 1, "{}", None, len(_SHARED))
        monkeypatch.undo()

        assert len(refused) == 1, "the version holding the bytes was not locked"
        assert _reads(store, "b", 1)[2] == "a@v=1"
        assert store.delete_artifact("a", 1)
        assert store.read_blob("b", 1) == _SHARED
        assert store.verify_artifacts() == []

    @pytest.mark.parametrize("together", [False, True], ids=["finalize", "together"])
    def test_bytes_deleted_since_the_look_are_not_read(
        self, store, competitor, monkeypatch, together
    ):
        if store.dialect.name == "sqlite":
            pytest.skip("it looks under SQLite's write lock, which no delete gets past")
        _stored_once(store, "a", "prov-a")
        look = ArtifactStore._equal_bytes

        def deleted_after_the_look(conn, *args):
            found = look(conn, *args)
            if found is not None and competitor.get_artifact(*found[0]) is not None:
                assert competitor.delete_artifact(*found[0])
            return found

        share = ArtifactStore._share_equal_bytes

        def share_with_a_delete_after_the_look(self, conn, staged, verified):
            # The look in the transaction, not the one hashing candidates before it.
            monkeypatch.setattr(ArtifactStore, "_equal_bytes", staticmethod(deleted_after_the_look))
            return share(self, conn, staged, verified)

        monkeypatch.setattr(ArtifactStore, "_share_equal_bytes", share_with_a_delete_after_the_look)
        staged = _staged(store, "b", "prov-b")
        if together:
            store.finalize_canonical_together([staged])
        else:
            store.finalize_artifact("b", 1, "{}", None, len(_SHARED))
        monkeypatch.undo()

        assert _reads(store, "b", 1) == ("ready", None, None)
        assert store.read_blob("b", 1) == _SHARED
        assert not _own_blob(store, "a", 1)
        assert store.verify_artifacts() == []

    def test_a_key_read_by_a_delete_s_check_goes_with_the_other_reader_deleted_meanwhile(
        self, store, competitor, monkeypatch
    ):
        """The first delete's check still sees the other reader; the other's delete
        commits and checks after it, finds none, and frees the key."""
        _stored_once(store, "a", "prov-a")
        _stored_once(store, "b", "prov-b")  # reads a@v=1's bytes
        sharing = ArtifactStore._sharing
        seen = []

        def other_deleted_after_the_look(conn, key):
            readers = sharing(conn, key)
            if not seen:
                seen.append(readers)
                assert competitor.delete_artifact("b", 1)
            return readers

        monkeypatch.setattr(ArtifactStore, "_sharing", staticmethod(other_deleted_after_the_look))
        assert store.delete_artifact("a", 1)
        monkeypatch.undo()

        assert seen == [[("b", 1)]]
        assert not _own_blob(store, "a", 1)

    def test_two_deletes_committed_before_either_check_free_the_key(
        self, store, competitor, monkeypatch
    ):
        _stored_once(store, "a", "prov-a")
        _stored_once(store, "b", "prov-b")  # reads a@v=1's bytes
        drop = ArtifactStore._drop_unread
        freed = []

        def other_deleted_first(self, keys):
            if self is store:
                assert competitor.delete_artifact("b", 1)
            freed.append(drop(self, keys))
            return freed[-1]

        monkeypatch.setattr(ArtifactStore, "_drop_unread", other_deleted_first)
        assert store.delete_artifact("a", 1)
        monkeypatch.undo()

        assert not _own_blob(store, "a", 1)
        assert ("a", 1) in freed[0]  # the other delete's check, which ran first

    @pytest.mark.parametrize("together", [False, True], ids=["finalize", "together"])
    def test_a_failed_delete_of_its_own_bytes_only_orphans_them(self, store, monkeypatch, together):
        _stored_once(store, "a", "prov-a")
        staged = _staged(store, "b", "prov-b")

        def refuse(*_args):
            raise OSError("the disk said no")

        monkeypatch.setattr(store.blob_store, "delete_blob", refuse)
        if together:
            (result,) = store.finalize_canonical_together([staged])
        else:
            result = store.finalize_artifact("b", 1, "{}", None, len(_SHARED))
        monkeypatch.undo()

        assert (result.id, result.state) == ("b", "ready")
        assert _reads(store, "b", 1)[2] == "a@v=1"
        assert _own_blob(store, "b", 1)  # orphaned, never read
        assert store.read_blob("b", 1) == _SHARED
        assert store.verify_artifacts() == []
        # The sweep that takes it takes the orphan too, and leaves the bytes it read.
        store.retire_ready("b", 1)
        _stored_once(store, "b", "prov-b2", _ipc_bytes(4))
        store.garbage_collect(collectable=[("b", 1)])
        assert not _own_blob(store, "b", 1)
        assert store.read_blob("a", 1) == _SHARED

    @pytest.mark.parametrize("together", [False, True], ids=["finalize", "together"])
    def test_a_crash_before_its_own_bytes_go_leaves_a_readable_store(
        self, store, monkeypatch, together
    ):
        _stored_once(store, "a", "prov-a")
        staged = _staged(store, "b", "prov-b")

        def crash(*_args):
            raise _Crash

        monkeypatch.setattr(store.blob_store, "delete_blob", crash)
        with pytest.raises(_Crash):
            if together:
                store.finalize_canonical_together([staged])
            else:
                store.finalize_artifact("b", 1, "{}", None, len(_SHARED))
        monkeypatch.undo()

        assert _reads(store, "b", 1) == ("ready", None, "a@v=1")
        assert store.read_blob("b", 1) == _SHARED
        assert store.verify_artifacts() == []

    @pytest.mark.parametrize("source", ["bytes", "file"])
    def test_an_import_whose_bytes_are_not_its_digest_is_refused(self, store, tmp_path, source):
        """Its digest is how another version comes to read its bytes (review finding 8)."""
        record = _record("imported", 1, "prov-imported", content_sha256="0" * 64, byte_size=3)
        blob = _SHARED
        if source == "file":
            blob = tmp_path / "upload"
            blob.write_bytes(_SHARED)

        with pytest.raises(ValueError, match="hash to"):
            store.import_artifact(record, blob)

        assert store.get_artifact("imported", 1) is None
        right = replace(record, content_sha256=hashlib.sha256(_SHARED).hexdigest())
        assert store.import_artifact(right, blob).written
        assert store.verify_artifacts() == []

    def test_an_import_with_no_digest_records_its_bytes_one(self, store, tmp_path):
        upload = tmp_path / "upload"
        upload.write_bytes(_SHARED)

        store.import_artifact(_record("imported", 1, "prov-imported", byte_size=3), upload)

        imported = store.get_artifact("imported", 1)
        assert imported.content_sha256 == hashlib.sha256(_SHARED).hexdigest()

    def test_bytes_under_an_attempt_s_key_are_never_read(self, store):
        """The attempt's signed upload URL may write its key until the window closes,
        which the store cannot see (second review, finding 3)."""
        attempt = "a" * 32
        built = store.create_artifact("built", "prov-built")
        store.write_blob("built", built, _SHARED, attempt=attempt)
        store.finalize_and_set_name("built", built, "{}", None, len(_SHARED), blob_attempt=attempt)

        _stored_once(store, "cell", "prov-cell")
        _stored_once(store, "late", "prov-late")

        assert _reads(store, "cell", 1)[2] is None
        assert _own_blob(store, "cell", 1)
        # The lowest version whose key nothing writes, not the lowest one.
        assert _reads(store, "late", 1)[2] == "cell@v=1"

    def test_an_attempt_s_bytes_a_version_reads_are_kept(self, store):
        attempt, lost = "a" * 32, "b" * 32
        version = store.create_artifact("x", "prov-x")
        store.write_blob("x", version, _SHARED, attempt=attempt)
        store.write_blob("x", version, b"partial", attempt=lost)
        store.finalize_and_set_name("x", version, "{}", None, len(_SHARED), blob_attempt=attempt)

        store.delete_attempt_blob("x", version, attempt)
        store.delete_attempt_blob("x", version, lost)

        assert store.read_blob("x", version) == _SHARED
        assert not store.blob_store.blob_exists(attempt_blob_id("x", lost), version)

    @pytest.mark.parametrize("then", ["cleanup_failed", "fill"])
    def test_a_failed_row_at_a_deleted_reader_s_number_takes_no_bytes_read(self, store, then):
        """A failed x@v=1 imported after x@v=1 went names the key y still reads
        (second review, finding 1)."""
        _stored_once(store, "x", "prov-x")
        _stored_once(store, "y", "prov-y")
        record = store.get_artifact("x", 1)
        assert store.delete_artifact("x", 1)
        store.import_artifact(replace(record, state="failed", content_sha256=None), None)

        if then == "cleanup_failed":
            assert store.cleanup_failed(max_age_seconds=0) == 1
        else:
            store.import_artifact(record, _SHARED)

        assert store.read_blob("y", 1) == _SHARED
        assert store.verify_artifacts() == []

    def test_a_sweep_frees_what_a_pointer_holds_when_claimed(self, store, competitor, monkeypatch):
        """The canonical's delete since the selection gave the pointer a copy of its own,
        which goes with it (second review, finding 2)."""
        _stored_once(store, "c", "dup")
        _stored_once(store, "p", "dup")  # overtaken: reads c@v=1's bytes
        copies = []
        reclaim = ArtifactStore._reclaim_blob

        def recorded(self, *args):
            copies.append(reclaim(self, *args))
            return copies[-1]

        def canonical_deleted(*args, **kwargs):
            if not copies:
                assert competitor.delete_artifact("c", 1)
            return _deletion_order(*args, **kwargs)

        monkeypatch.setattr(ArtifactStore, "_reclaim_blob", recorded)
        monkeypatch.setattr(store_module, "_deletion_order", canonical_deleted)
        result = store.garbage_collect(collectable=[("p", 1)])

        assert store.get_artifact("p", 1) is None
        assert len(copies) == 1
        assert not store.blob_store.blob_exists(attempt_blob_id("p", copies[0]), 1)
        assert result["deleted_bytes"] == len(_SHARED)

    def test_the_byte_cap_takes_a_key_s_readers_together_or_not_at_all(self, store):
        """The pointer rule keeps the canonical, so the other reader of its bytes stays
        too: alone it frees nothing (second review, finding 4)."""
        _stored_once(store, "c", "dup")
        _stored_once(store, "p", "dup")  # a pointer at c@v=1, used just now
        _stored_once(store, "r", "prov-r")  # reads c@v=1's bytes
        for artifact_id in ("c", "r"):
            _used_ago(store, artifact_id, 10_000)
        sweep = {"max_bytes": 1, "collect_latest": True, "min_idle_seconds": 100}

        assert store.garbage_collect(dry_run=True, **sweep)["collected"] == []
        assert store.garbage_collect(**sweep)["deleted_count"] == 0
        assert all(store.get_artifact(artifact_id, 1) for artifact_id in ("c", "p", "r"))

    def test_an_import_repairs_lost_bytes_of_a_row_with_an_empty_digest(self, store):
        """'' is no digest, as NULL is (second review, finding 5)."""
        version = store.create_artifact("x", "prov-x")
        store.write_blob("x", version, _SHARED)
        store.finalize_artifact("x", version, "{}", None, len(_SHARED), content_sha256="")
        store.blob_store.delete_blob("x", version)

        store.import_artifact(store.get_artifact("x", version), _SHARED)

        assert store.read_blob("x", version) == _SHARED

    def test_a_sweep_looks_a_key_up_once_however_many_readers_go(self, store, monkeypatch):
        """Second review, finding 6."""
        for artifact_id in ("a", "b", "c"):
            _stored_once(store, artifact_id, f"prov-{artifact_id}")
        looked: list[str] = []
        sharing = ArtifactStore._sharing

        def counted(conn, key):
            looked.append(key)
            return sharing(conn, key)

        monkeypatch.setattr(ArtifactStore, "_sharing", staticmethod(counted))
        store.garbage_collect(collectable=[("a", 1), ("b", 1), ("c", 1)])

        assert looked.count("a@v=1") == 1
        assert not _own_blob(store, "a", 1)

    def test_an_earlier_output_is_held_before_a_later_one_comes_to_read_its_bytes(
        self, store, competitor, monkeypatch
    ):
        """A delete of the first row cannot land between the call's look and its write,
        leaving the second ready with no bytes (third review, finding 1): an earlier
        output is a holder only once this call's UPDATE made it ready, and holds it."""
        first = _staged(store, "x", "prov-x")
        second = _staged(store, "y", "prov-y")  # reads x@v=1's bytes
        look = ArtifactStore._equal_bytes
        refused = []

        def delete_meanwhile(conn, *args):
            if not refused:
                try:
                    refused.append(competitor.delete_artifact("x", 1))
                except competitor.dialect.operational_error as exc:
                    refused.append(exc)
            return look(conn, *args)

        share = ArtifactStore._share_equal_bytes

        def share_with_a_delete_meanwhile(self, conn, staged, verified):
            # The look in the transaction, not the one hashing candidates before it.
            monkeypatch.setattr(ArtifactStore, "_equal_bytes", staticmethod(delete_meanwhile))
            return share(self, conn, staged, verified)

        monkeypatch.setattr(ArtifactStore, "_share_equal_bytes", share_with_a_delete_meanwhile)
        store.finalize_canonical_together([first, second])
        monkeypatch.undo()

        assert isinstance(refused[0], Exception), "the staged row was not locked"
        assert _reads(store, "y", 1) == ("ready", None, "x@v=1")
        assert store.read_blob("y", 1) == _SHARED

    def test_the_byte_cap_still_takes_a_manifest_whose_file_a_pointer_keeps(self, store):
        """Only a key's readers go together or not at all: a folder's manifest goes
        without the file its pointer keeps (third review, finding 3)."""
        _stored_once(store, "f", "prov-f")
        _stored_once(store, "m", "prov-m", _ipc_bytes(4), requires=[("f", 1)])
        _stored_once(store, "p", "prov-f")  # a pointer at f@v=1, used just now
        for artifact_id in ("f", "m"):
            _used_ago(store, artifact_id, 10_000)
        sweep = {"max_bytes": 1, "collect_latest": True, "min_idle_seconds": 100}

        planned = store.garbage_collect(dry_run=True, **sweep)["collected"]
        store.garbage_collect(**sweep)

        assert [(c["artifact_id"], c["version"]) for c in planned] == [("m", 1)]
        assert [a for a in ("f", "m", "p") if store.get_artifact(a, 1)] == ["f", "p"]

    def test_a_sweep_counts_only_bytes_it_deleted(self, store, monkeypatch):
        """Third review, finding 5."""
        _stored_once(store, "x", "prov-x")

        def refuse(*_args):
            raise OSError("the disk said no")

        monkeypatch.setattr(store.blob_store, "delete_blob", refuse)
        result = store.garbage_collect(collectable=[("x", 1)], collect_latest=True)
        monkeypatch.undo()

        assert (result["deleted_count"], result["deleted_bytes"]) == (1, 0)

    def test_a_sweep_counts_no_bytes_already_gone(self, store):
        """Fourth review, nit 4: a delete of an absent blob frees nothing."""
        _stored_once(store, "x", "prov-x")
        assert store.blob_store.delete_blob("x", 1)

        result = store.garbage_collect(collectable=[("x", 1)], collect_latest=True)

        assert (result["deleted_count"], result["deleted_bytes"]) == (1, 0)


class TestTheCapGoesOnPastWhatItsRulesKeep:
    """The cap counts what it takes before the gap, pointer and folder rules keep some
    of it back, and then went on to nothing: a store stayed over its cap pass after
    pass (audit G3). A failed version a staying one requires was counted gone by the
    selection and kept by the claim, so a dry run named what the sweep never took
    (audit G2)."""

    @pytest.fixture
    def store(self, backend_store):
        return backend_store

    @staticmethod
    def _put(store, artifact_id: str, size: int, **kwargs) -> int:
        version = store.create_artifact(
            artifact_id, f"prov-{artifact_id}-{size}", minted=True, **kwargs
        )
        store.write_blob(artifact_id, version, b"x" * size)
        store.finalize_artifact(artifact_id, version, "{}", None, size)
        return version

    def test_a_top_the_gap_rule_keeps_is_passed_over(self, store):
        self._put(store, "m", 10)
        self._put(store, "m", 1000)  # m's top: kept while m@1, used later, stays
        self._put(store, "o", 500)
        self._put(store, "o", 501)
        _used_ago(store, "m", 60, version=1)
        _used_ago(store, "m", 30 * 86400, version=2)
        _used_ago(store, "o", 86400)

        result = store.garbage_collect(max_bytes=1000)

        assert result["store_bytes"] - result["deleted_bytes"] <= 1000

    def test_a_failed_version_a_staying_one_requires_is_planned_as_it_is_swept(self, store):
        store.fail_artifact("x", store.create_artifact("x", "prov-x-failed", minted=True))
        self._put(store, "x", 1000)
        self._put(store, "m", 10, requires=[("x", 1)])  # used just now: it stays
        _used_ago(store, "x", 10 * 86400)

        assert _swept(store, [("x", 1), ("x", 2), ("m", 1)], max_idle_days=1) == set()


class TestWhyAStoreStaysOverItsCap:
    """``current_bytes`` and ``recent_bytes``: what no policy may take, and what only
    the idle floor kept, each blob key once (strata#1831)."""

    @pytest.fixture
    def store(self, backend_store):
        return backend_store

    SWEEP = {"max_bytes": 1, "min_idle_seconds": 3600}

    @staticmethod
    def _sizes(*blobs: bytes) -> int:
        return sum(len(blob) for blob in blobs)

    def test_current_values_alone_over_the_cap(self, store):
        """A current value and the earlier version it read stay, whatever their idle time."""
        up, down = _ipc_bytes(5), _ipc_bytes(7)
        _stored_once(store, "up", "p-up-1", up)
        _stored_once(store, "up", "p-up-2", _ipc_bytes(6))
        _stored_once(store, "down", "p-down", down, input_versions=_READS_UP_1)
        _used_ago(store, "up", 10_000)
        _used_ago(store, "down", 10_000)

        result = store.garbage_collect(**self.SWEEP)

        assert result["deleted_count"] == 0
        assert (
            result["current_bytes"] == result["store_bytes"] == self._sizes(up, _ipc_bytes(6), down)
        )
        assert result["recent_bytes"] == 0

    def test_earlier_versions_inside_the_idle_window_over_the_cap(self, store):
        early, current = _ipc_bytes(40), _ipc_bytes(1)
        _stored_once(store, "x", "p-x-1", early)
        _stored_once(store, "x", "p-x-2", current)

        result = store.garbage_collect(max_bytes=len(early), min_idle_seconds=3600)

        assert result["deleted_count"] == 0
        assert (result["current_bytes"], result["recent_bytes"]) == (len(current), len(early))
        assert result["current_bytes"] <= len(early) < result["store_bytes"]

    def _both(self, store) -> None:
        """x@1 idle (the cap takes it), x@2 recently used, x@3 and y@1 current."""
        for version, rows in ((1, 20), (2, 30), (3, 4)):
            _stored_once(store, "x", f"p-x-{version}", _ipc_bytes(rows))
        _stored_once(store, "y", "p-y", _ipc_bytes(5))
        _used_ago(store, "x", 10_000, version=1)
        _used_ago(store, "x", 10_000, version=3)
        _used_ago(store, "y", 10_000)

    def test_both(self, store):
        self._both(store)

        result = store.garbage_collect(**self.SWEEP)

        assert store.get_artifact("x", 1) is None
        assert result["deleted_bytes"] == len(_ipc_bytes(20))
        assert result["current_bytes"] == self._sizes(_ipc_bytes(4), _ipc_bytes(5))
        assert result["recent_bytes"] == len(_ipc_bytes(30))

    def test_a_shared_key_is_counted_once(self, store):
        """p@1 and q@1 read one key; r@1 reads the key of q@2, a current value."""
        shared, other = _ipc_bytes(20), _ipc_bytes(30)
        _stored_once(store, "p", "p-p-1", shared)
        _stored_once(store, "q", "p-q-1", shared)
        _stored_once(store, "r", "p-r-1", other)
        _stored_once(store, "p", "p-p-2", _ipc_bytes(2))
        _stored_once(store, "q", "p-q-2", other)
        _stored_once(store, "r", "p-r-2", _ipc_bytes(3))
        for artifact_id in "pqr":
            _used_ago(store, artifact_id, 10_000, version=2)
        assert _reads(store, "q", 1)[2] == "p@v=1"
        assert _reads(store, "q", 2)[2] == "r@v=1"

        result = store.garbage_collect(**self.SWEEP)

        assert result["deleted_count"] == 0
        assert result["current_bytes"] == self._sizes(_ipc_bytes(2), other, _ipc_bytes(3))
        assert result["recent_bytes"] == len(shared)
        assert result["current_bytes"] + result["recent_bytes"] == result["store_bytes"]

    def test_a_dry_run_says_what_the_sweep_finds(self, store):
        self._both(store)

        planned = store.garbage_collect(dry_run=True, **self.SWEEP)
        swept = store.garbage_collect(**self.SWEEP)

        fields = ("store_bytes", "deleted_bytes", "current_bytes", "recent_bytes")
        assert [planned[f] for f in fields] == [swept[f] for f in fields]
        assert (planned["dry_run"], swept["dry_run"]) == (True, False)

    def _left(self, result) -> int:
        """What stays: the two figures never exceed it."""
        left = result["store_bytes"] - result["deleted_bytes"]
        assert result["current_bytes"] + result["recent_bytes"] <= left
        return left

    def test_a_recent_pointer_keeps_its_idle_canonical(self, store):
        big, c2, q2 = _ipc_bytes(40), _ipc_bytes(1), _ipc_bytes(2)
        _stored_once(store, "c", "p-c-1", big)
        _stored_once(store, "c", "p-c-2", c2)
        _stored_once(store, "q", "p-c-1", big)  # q@1 points at c@1
        _stored_once(store, "q", "p-q-2", q2)
        _used_ago(store, "c", 10_000)
        _used_ago(store, "q", 10_000, version=2)
        assert _reads(store, "q", 1)[1] == "c@v=1"

        result = store.garbage_collect(**self.SWEEP)

        assert result["deleted_count"] == 0
        assert result["current_bytes"] == self._sizes(c2, q2)
        assert result["recent_bytes"] == len(big)
        assert self._left(result) == self._sizes(big, c2, q2)

    def test_a_recent_lower_version_keeps_a_minted_id_s_idle_top(self, store):
        low, top = _ipc_bytes(1), _ipc_bytes(40)
        _stored_once(store, "m", "p-m-1", low, minted=True)
        _stored_once(store, "m", "p-m-2", top, minted=True)
        _used_ago(store, "m", 10_000, version=2)

        result = store.garbage_collect(**self.SWEEP)

        assert result["deleted_count"] == 0
        assert (result["current_bytes"], result["recent_bytes"]) == (0, self._sizes(low, top))

    def test_a_recent_manifest_keeps_its_idle_file_and_that_id_s_top(self, store):
        file, top, m1, m2 = _ipc_bytes(40), _ipc_bytes(1), _ipc_bytes(2), _ipc_bytes(3)
        _stored_once(store, "f", "p-f-1", file, minted=True)
        _stored_once(store, "f", "p-f-2", top, minted=True)
        _stored_once(store, "man", "p-man-1", m1, requires=[("f", 1)])
        _stored_once(store, "man", "p-man-2", m2)
        _used_ago(store, "f", 10_000)
        _used_ago(store, "man", 10_000, version=2)

        result = store.garbage_collect(**self.SWEEP)

        assert result["deleted_count"] == 0
        assert result["current_bytes"] == len(m2)
        assert result["recent_bytes"] == self._sizes(file, top, m1)

    def test_a_recent_manifest_keeps_its_exempt_files(self, store):
        """Strata's shape: a folder's files are exempt ids, kept while a manifest is."""
        a, b, m1, m2 = _ipc_bytes(40), _ipc_bytes(1), _ipc_bytes(2), _ipc_bytes(3)
        _stored_once(store, "file-a", "p-fa", a, minted=True)
        _stored_once(store, "file-b", "p-fb", b, minted=True)
        _stored_once(store, "man", "p-man-1", m1, requires=[("file-a", 1)])
        _stored_once(store, "man", "p-man-2", m2, requires=[("file-b", 1)])
        for artifact_id in ("file-a", "file-b"):
            _used_ago(store, artifact_id, 10_000)
        _used_ago(store, "man", 10_000, version=2)

        result = store.garbage_collect(
            **self.SWEEP, exempt=lambda artifact_id: artifact_id.startswith("file-")
        )

        assert result["deleted_count"] == 0
        assert result["current_bytes"] == self._sizes(b, m2)
        assert result["recent_bytes"] == self._sizes(a, m1)

    def test_an_exempt_id_s_versions_are_in_neither(self, store):
        """Only ``collectable`` takes them: no floor keeps them, recently used or not."""
        old, recent, current = _ipc_bytes(40), _ipc_bytes(30), _ipc_bytes(1)
        for version, data in enumerate((old, recent, current), start=1):
            _stored_once(store, "e", f"p-e-{version}", data)
        _used_ago(store, "e", 10_000, version=1)

        result = store.garbage_collect(**self.SWEEP, exempt=lambda artifact_id: artifact_id == "e")

        assert result["deleted_count"] == 0
        assert (result["current_bytes"], result["recent_bytes"]) == (len(current), 0)
        assert self._left(result) == self._sizes(old, recent, current)

    def test_a_tenant_s_sweep_counts_its_own_bytes(self, store):
        """With ``include_tenantless`` the legacy rows count too; another tenant's never."""
        acme, legacy, other = (_ipc_bytes(n) for n in (1, 2, 3))
        recent_legacy, recent_other = _ipc_bytes(30), _ipc_bytes(40)
        _stored_once(store, "a", "p-a", acme, tenant="acme")
        _stored_once(store, "n", "p-n-1", recent_legacy)
        _stored_once(store, "n", "p-n-2", legacy)
        _stored_once(store, "o", "p-o-1", recent_other, tenant="other")
        _stored_once(store, "o", "p-o-2", other, tenant="other")
        for artifact_id in "ano":
            _used_ago(store, artifact_id, 10_000, version=2 if artifact_id != "a" else 1)

        own = store.garbage_collect(dry_run=True, tenant="acme", **self.SWEEP)
        with_legacy = store.garbage_collect(
            dry_run=True, tenant="acme", include_tenantless=True, **self.SWEEP
        )

        assert (own["store_bytes"], own["current_bytes"], own["recent_bytes"]) == (
            len(acme),
            len(acme),
            0,
        )
        assert (
            with_legacy["store_bytes"],
            with_legacy["current_bytes"],
            with_legacy["recent_bytes"],
        ) == (
            self._sizes(acme, recent_legacy, legacy),
            self._sizes(acme, legacy),
            len(recent_legacy),
        )

    def test_with_collect_latest_a_recent_current_value_counts_as_recent(self, store):
        old, current = _ipc_bytes(40), _ipc_bytes(1)
        _stored_once(store, "x", "p-x-1", old)
        _stored_once(store, "x", "p-x-2", current)
        _used_ago(store, "x", 10_000, version=1)

        result = store.garbage_collect(**self.SWEEP, collect_latest=True)

        assert store.get_artifact("x", 1) is None
        assert (result["current_bytes"], result["recent_bytes"]) == (0, len(current))
        assert self._left(result) == len(current)

    def test_a_recent_reader_keeps_the_other_readers_of_its_key(self, store):
        """s@1 reads r@1's bytes: the cap takes a key's readers together, so s@1 stays
        with r@1, and s@2, its minted id's top, stays above it."""
        shared, top, r2 = _ipc_bytes(20), _ipc_bytes(40), _ipc_bytes(1)
        _stored_once(store, "r", "p-r-1", shared)
        _stored_once(store, "r", "p-r-2", r2)
        _stored_once(store, "s", "p-s-1", shared, minted=True)
        _stored_once(store, "s", "p-s-2", top, minted=True)
        _used_ago(store, "r", 10_000, version=2)
        _used_ago(store, "s", 10_000)
        assert _reads(store, "s", 1)[2] == "r@v=1"

        result = store.garbage_collect(**self.SWEEP)

        assert result["deleted_count"] == 0
        assert result["current_bytes"] == len(r2)
        assert result["recent_bytes"] == self._sizes(shared, top)
