# API reference

Every module and what it exports. The guides, [the ledger](ledger.md) and
[PyTorch checkpoints](torch.md), show how the pieces fit together.

## Modules

The package exports nothing at its top level; a consumer imports each module.

- `vestigo.store`: `ArtifactStore(artifact_dir, blob_store=None, dialect=None,
  read_only=False)`, the versioned artifacts with their names, aliases, tags,
  publications, retention (roots through `retain`, a pin among them;
  `require`, `requires=` on `create_artifact`)
  and audit log; `list_artifacts` and `stats` with `exclude_id_prefix=`, which
  leaves out the versions whose id starts with it (a consumer's bookkeeping);
  `install_guards()` (Postgres), triggers that refuse rewriting a finished version or
  the bytes it reads, deleting a held one or truncating a ledger table, for anyone;
  `finalize_canonical_together` for the `StagedVersion` records (a `building`
  version whose bytes are written) that a release's `accept` also takes. A version
  that either one makes ready reads the bytes of another version of its tenant with
  the same digest and size, once both copies hash to that digest, and keeps no copy;
  `promote_version`, which makes a copy of an earlier version the id's latest, and
  `stage_promotion`, the same copy left `building` under `release_id=` for a
  release to make current with the rest of its outputs;
  `register_validator(content_type, validate)`; the
  `ArtifactVersion` record; `ALL_TENANTS` (an `AllTenants`), the whole-store
  reads' default tenant; the results as `TypedDict`s (`AuditEntry`,
  `AliasChange` and `PendingChange`, `RetentionRoot`, `GcResult` with its
  `CollectedVersion`s and its `current_bytes` and `recent_bytes`, which say why a
  store stays over its cap (what no policy may take, and what only the idle floor
  kept), `StoreStats` and `StoreUsage`, `VerifyFinding`);
  `get_artifact_store` and `reset_artifact_store` for the process-wide instance;
  the records it returns (`ArtifactName`, `ArtifactAlias`, `Publication`,
  `NameStatus` with its `InputChange`s, and `ImportedArtifact`, where an import
  landed); `publication_id(token)`, the digest the store keeps for a token, and
  `publication_key(token_or_id)`, the stored key for either; the errors it raises
  (`ArtifactNotFoundError`, `ArtifactIdTaken`, `ArtifactImportConflict` and its
  `ArtifactImportInProgress`, `ImportStagingLost` once an upload outlasts
  `IMPORT_STAGING_TTL_SECONDS`, `BuildLeaseLost`, `StoreSchemaMismatch`, and
  `BlobNotVerified` from `read_blob(..., verify=True)`, whose bytes did not hash to
  the version's recorded digest or which records none);
  `reject_unsafe_artifact_id(artifact_id)`, the check every id passes;
  `attempt_blob_id(artifact_id, attempt)`, the blob id a build attempt writes under;
  `BuildFence`, the type of a finalize's `fence=`.
- `vestigo.sql_backend`: `SqliteDialect` (the default) and
  `PostgresDialect(dsn, *, schema=None)`, passed as `dialect=` to the stores (`schema`
  puts the ledger's tables in that existing schema, whatever the connection's
  `search_path`); `SqlDialect` and
  `StoreConnection`, the protocols they satisfy, whose `execute` binds `SqlValue`s
  and returns a `StoreCursor` of `StoreRow`s; `one(cursor)`, the row a query
  returns without fail. Among the protocol's methods, `begin_write(conn, key)`
  serializes writers on a key and `share_write(conn, key)` holds it shared, which
  every writer that can create a hold takes before any other lock and a sweep batch
  takes exclusively, and `server_time(conn)` is the database's clock, which lease
  decisions read; `create_tables(dialect, table, ddl)`, a consumer's own tables
  beside the ledger's, created once per database under a lock keyed on `table`;
  `translate_placeholders(sql)`, a query's `?` placeholders as Postgres's `%s`, and
  `advisory_lock_id(key)`, the Postgres advisory lock a key maps to.
- `vestigo.blob_store`: `BlobSettings`, `LocalBlobStore`, `S3BlobStore`,
  `GCSBlobStore`, `AzureBlobStore` and `BlobStore`, the base they share;
  `azure_account_url(endpoint_url, account_name)`, an account's blob URL;
  `get_object_store_errors()`, the process-wide `ObjectStoreErrors`, failed
  object-store calls counted by operation for a consumer's metric; each object
  store's `objects(path)` lists a key, or a prefix ending in `/`, of its bucket (not
  under the store's prefix) as each object's key, size and a name for its bytes,
  which `vestigo.torch` pins a `Remote` input to. Every store's
  `adopt_blob_file(artifact_id, version, path)` publishes a complete local file and
  consumes it; the local store renames it into place (0600, durable on return) and
  copies a symlink, a hard-linked file or one on another filesystem, so the caller
  must hold the file alone. With `durable=False`
  the local store fsyncs nothing, a copy included, and `sync_blob(artifact_id, version)`
  flushes the blob and its directory later; the object stores are durable on return
  either way and their `sync_blob` does nothing.
  `ArtifactStore.adopt_blob_file(..., attempt=None, durable=True)` and
  `ArtifactStore.sync_blob(..., attempt=None)` do it under a build attempt's key.
  Every store's `copy_blob(source_id, source_version, artifact_id, version)` stores a
  blob's bytes under another key and returns False, writing nothing, when the source is
  absent: the local store hard-links the file (a copy where links fail), the others
  stream it through a staged upload. `ArtifactStore.copy_blob(source_id, source_version,
  artifact_id, version, content_sha256, attempt=None)` copies the bytes a version reads,
  wherever they are kept, for a writer that hashed its output and found it already
  stored; it writes nothing and returns False unless the source is ready or superseded,
  of the version's tenant, records `content_sha256` and keeps its bytes under a key no
  build attempt still writes, and the version is `building`. It hashes the bytes once
  written and removes them, returning False, when they differ. The finalize then shares them
  like any equal bytes (`blob_of`), so the local store holds them once throughout.
  A finalize and a release flush every output's bytes (`sync_blobs(keys)`, each file
  then the directory once) before its row is ready, so a caller's own sync only takes
  that wait off their path. The flush reaches this host's page cache only: a writer on
  another host sharing the blob directory over a network filesystem syncs its own.
- `vestigo.build_store`: `BuildStore(db_path, dialect=None, clock=None)`,
  whose `close()` closes the dialect it made when none was passed and whose `now()` is
  the time every lease decision reads (the injected clock, else the database's),
  the builds with their leases and attempts (`create_build`, `open_attempt` with
  the attempt's `principal`, `open_attempt_within`, `renew_lease`, `lapse_lease`,
  `find_open_build`, `open_build` (an external build with its first attempt open, unless
  one of its computation is open, which it returns instead; with `beside`, the new build
  even when another of its computation is open), `complete_attempt_within`,
  `list_runnable_builds` for the builds whose `dispatch` is `runner`; the lineage reads `builds_of(executor_ref)`,
  `attempts_of(build_id)` and `attempts_resumed_from(release_id)`); a runner's
  steps (`claim_build`, `start_build`, `update_build_output`, `complete_build`,
  `complete_within`, `fail_build`, `reclaim_expired_build`, `list_expired_leases`)
  and console output (`append_console_chunk`, `take_console_chunks`,
  `delete_console_chunks`); the blob keys an attempt may write (`record_attempt`,
  `settled_attempts`, `forget_attempt`); `get_build`, `get_attempt`,
  `list_builds_by_tenant`, `cleanup_old_builds` and `get_stats`; `BuildState`
  (`to_dict()` a `BuildRecord`), `AttemptState`, `BuildStats`, `DISPATCHES`;
  `get_build_store` and `reset_build_store` for the process-wide instance.
- `vestigo.releases`: `ReleaseStore(artifacts, builds, clock=None)` (by default the
  build store's `now()`), a build's checkpoint and final releases (`prepare`, `attach`, `mark_prepared`,
  `accept`, `abandon`, `resume`, `apply` for operations between releases, fenced
  as an acceptance is; `get`, `bundle`, `releases_of`, `latest_accepted`,
  `bundles_of`, `collectable_checkpoints` with its `keep` bound, `reference`,
  `authority`); `lease_held(conn, build_id, attempt, now)`, the fence on a
  transaction of the caller's; `Release`, `ReleaseBundle` and the `ReleaseError`
  family (`ReleaseRejected` with its `ReleaseOvertaken`, `ReleaseIncomplete`,
  `ReleaseOutOfOrder`, `OperationFailed`); `KINDS`, a release's kinds, `UNSETTLED`,
  its states before it settles, and `HEAD_ROOT_KIND`, the retention root kind a
  reference holds its release's outputs under.
- `vestigo.operations`: the typed operations a release runs in its transaction
  (`CheckBuildLease`, `AssertReferenceRevision`, `AssignAuthority`,
  `AdvanceReference`, `InsertAuditEvent`), with `to_json` and `from_json`;
  `Operation`, their union, and `AuditEvent`, what `InsertAuditEvent` records.
- `vestigo.graph`: `GraphStore` (reached as `ArtifactStore.graph`: `put_batch`,
  `put_batch_on(conn, specs, *, tenant=None)`, the same on the caller's
  transaction, `get` (a `NodeRecord`), `inputs` (its `InputEdge`s), `ancestors`,
  `dependents`, `topological_order`; `link`, `links`, `linked_from` for relations
  outside any id, `reconstructed_from` among them), `NodeSpec`, `Edge`, `Link`,
  `NodeId` (64 lowercase hex characters),
  `Traversal(max_depth=MAX_DEPTH, max_nodes=MAX_NODES)` and `DEFAULT_TRAVERSAL`,
  the `CGN1` and `CGD1` encoders (`node_id`, `cgn1_envelope`, `graph_definition_id`,
  `cgd1_envelope`) with `canonical_role` and `canonical_domain`, the bytes they
  hash a role and a domain as, and `identity_scope`.
- `vestigo.provenance`: `TransformSpec(executor, params, inputs)` and its
  `canonical_json`, `compute_provenance_hash(input_hashes, spec)`,
  `derive_subkey(parent_hash, *labels)` with `checkpoint_output_key` and
  `run_output_key`, `parse_transform_spec`.
- `vestigo.uris`: `set_uri_scheme`, `uri_scheme`, `DEFAULT_URI_SCHEME`
  (`vestigo`), `artifact_uri`, `artifact_uri_prefix`, `name_uri_prefix`,
  `parse_artifact_uri`, `parse_name_uri`, `LATEST_VERSION`.
- `vestigo.tables`: `LEDGER_TABLES`, the tables the ledger owns with their
  copy order, and `TRANSIENT_TABLES`.
- `vestigo.file_modes`: `private_dir`, `private_file`, `narrow`, the modes the
  stores create their directories and files with (`PRIVATE_DIR`, `PASS_THROUGH_DIR`,
  `PRIVATE_FILE`).
- `vestigo.digests`: `FileDigests(path=None, *, clock=None)`, local files'
  sha256 remembered by their stat in a SQLite file (`None`: the machine's), with
  `cached`, `cached_many` (never read a file), `digest`, `digest_many` (the misses
  read on threads, remembered in one write; `stats=` a walk's own, `workers=` the
  threads, `settled_only=` raises `FileChanged` at the first file changed while it
  was read), `prune(root, seen, walked_at=)` (keeps what was remembered since
  `walked_at`, the instance's `now()` read before the walk) and `close` (a use after
  it raises), each digest a `Digest(sha256, settled)`; a digest unused for 90 days is forgotten. It imports
  no torch.
- `vestigo.checkpoint_files`: the layout of a checkpoint made of files
  (`file_params`, `manifest_params`, `manifest`, `files_of`, `step_of`,
  `checked_path`; `FILE`, `MANIFEST` and `STEP`, the params keys it records), which
  `vestigo.torch` writes and a host publishing for a trainer records; it imports no
  torch.
- `vestigo.torch` (the `torch` extra): PyTorch checkpoints as releases.
  `Ledger(artifact_dir, *, dsn=None, blobs=None, lease_seconds=60.0,
  writable_seconds=604800.0, signing_key=None, verify_key=None)` (Postgres
  metadata and an object store through `RemoteBlobs(backend, bucket, prefix,
  settings)`, for ranks on several machines; `Ledger.config` is the same as a
  picklable `LedgerConfig`, which each rank and writer opens itself) with
  `run(model, optimizer, *, loss, version, inputs=None, config=None,
  from_release=None, checkpointing=None)`, which defines the
  model and program nodes (a model's class and `state_dict` schema under a
  declared version; a program's loss with its settings and optimizer over it) and resumes the
  computation's unfinished execution or starts one, branching from
  `from_release` when given. The `Run` it returns owns a `torch_checkpointing`
  `CheckpointManager` (synchronous saves by default, or the `checkpointing`
  config) over `LedgerStorage`, `torch_checkpointing`'s `Storage` over the
  ledger, where each write stages a version and each read is checked against the
  accepted digest: `Run.save(step, state)` saves each module or optimizer by its
  `state_dict` as one release, accepted by rank 0 after the barrier only
  while the run holds its lease, and `Run.restore(state)` loads them back in
  place, each file checked against its digest. `define_model`,
  `define_program` (each returning a `Definition`), `start`, `resume`, `branch`
  and `find` are the explicit steps, and `computation_key(program, inputs=None,
  init=None)` the key they find an execution by. An input (`Input`) is a `Path`, a
  `Remote` or a `str`. A `Path` in `inputs` is pinned to its bytes in the key, and a
  checkpoint or finish after those bytes change raises `InputChanged`; a `Remote`
  (`s3://`, `gs://`, `az://`, a key or a prefix) is pinned to its object
  store's names for the bytes and listed again at each check; a `str` is a
  label taken as given. In a process group every rank calls `Ledger.run`
  (as it calls `DistributedDataParallel`) with its own copy of the inputs:
  rank 0 holds the lease, a rank that runs another config or other bytes
  stops every rank, and a synchronous `save` and `finish` give every rank
  rank 0's outcome.
  `Run.execution_id`, `attempt`, `computation_key`, `rank`, `world` and `manager`
  (its `CheckpointManager`); `release_of`, `set_head`, `finish` (which keeps the
  checkpoint the run ended on; `Ledger.final_checkpoint`).
  `Ledger.release_of(execution_id, step)` is an execution's newest accepted checkpoint
  of a step, and `Ledger.checkpoint_id(release_id)` the checkpoint id an accepted
  release loads from.
  `Ledger.collect(keep=)` deletes the checkpoints no execution needs: an unfinished
  run keeps its newest `keep` and the one it resumed from, a finished run the one it
  ended on, heads and an unfinished branch's source stay, and the staged files of a
  save that can no longer be released go, as do failed rows; it returns a
  `CollectResult`, the store's `GcResult` with the orphans it found.
  `Ledger.derive(from_release, name, outputs)` publishes what was computed
  from an accepted checkpoint (an export, evaluation metrics) as a release of
  its own, which keeps only its own outputs; `Ledger.derived` finds it again,
  and a name derived from a later checkpoint is derived from no earlier one.
  `Ledger.execution` returns an execution's record, an `Execution` (program,
  input pins, the checkpoint it branched from, its `Attempt`s and checkpoints);
  `Ledger.executions(of, reading=)` finds those of a program or a model and
  those that read an input's bytes, `Ledger.resumed_from` the `Attempt`s that
  continued from a release, `Ledger.descendants` a run's branches at any
  depth.
  `Ledger(signing_key=)` (the `sign` extra) has each rank sign its report and
  rank 0 sign each checkpoint's manifest with Ed25519, and `verify_key=` makes
  every load take the files from the signed manifest and check their bytes
  before deserializing.
  `Ledger.load(release_id, state)` loads a checkpoint as `Run.restore` does,
  for a job with no run (an evaluation, a promotion gate); `Ledger.configure`
  points a `CheckpointManager.Config` at the same load-only storage, a
  `LedgerStorageConfig`.
  `Run.observe(exported_program,
  scope=, coverage=)` records an `ExportedProgram` as an observed
  implementation (the PT2 archive with its versions and constraints; no
  node changes), `Ledger.observations` lists them.
  `HostedRun(host)` saves and restores for a trainer whose run another system
  holds (a Strata cell): the `Host` (`checkpoint_files`, `restore_files`)
  publishes each checkpoint's files in the layout `Ledger.load` reads.
  `EXECUTOR` and `DERIVE_EXECUTOR` name the executors of a run's and a derivation's
  specs, `MODEL_DOMAIN` and `PROGRAM_DOMAIN` the graph domains of its nodes, and
  `ROOT` the root of every checkpoint id.
  [`docs/torch.md`](torch.md) is the guide, opening with a
  quick start (`examples/torch/quickstart.py`);
  [`examples/torch/`](../examples/torch/) also
  trains, resumes after a crash, branches, runs on two ranks under `torchrun`,
  and gates a signed checkpoint before it ships (with a tamper drill).

## URIs

Artifact and name URIs are `{scheme}://artifact/{id}@v={n}` and
`{scheme}://name/{name}`; the scheme is `vestigo` unless the consumer calls
`vestigo.uris.set_uri_scheme` once at import (Strata uses `strata`). The
scheme is persisted in `input_versions` rows, so a store keeps the scheme it
was written under.
