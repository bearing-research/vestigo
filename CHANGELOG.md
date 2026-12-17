# Changelog

All notable changes to vestigo are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

## 0.11.0 - 2026-12-17

### Added

- `ArtifactStore.copy_blob(source_id, source_version, artifact_id, version,
  content_sha256, attempt=None)` writes as a version's bytes the bytes another version
  reads (through a pointer or `blob_of` alike), only when that version is ready or
  superseded, of the same tenant, records `content_sha256` and keeps its bytes under a
  key no build attempt still writes, and the target is `building`; the bytes written
  are hashed and removed when they differ. `BlobStore.copy_blob`
  does the same for a blob key. Both return False, writing nothing, when they do not
  copy. The local store hard-links the file, falling back to a copy where links fail;
  the object stores stream it through a staged upload. For a writer that hashed an
  output and found it already stored: the finalize shares the bytes as before, so on
  the local store a forced rerun of unchanged outputs needs no disk for a second copy
  (strata#1876). (#154)
- `ArtifactStore.read_blob(..., verify=True)` hashes the bytes it read and raises the
  new `BlobNotVerified` unless they match the version's recorded `content_sha256`,
  through a pointer or shared bytes alike, or when the version records no digest or is
  not ready or superseded. Missing bytes, and a version with no row, read as `None`; a
  build attempt's bytes cannot be read verified. (#151)
- `PostgresDialect(dsn, schema=...)` puts the ledger's tables in that schema, which must
  exist: every connection's `search_path` is the schema alone. The DSN's own `options`
  could not do it, since vestigo replaces them with its lock timeout. A name of letters,
  digits and underscores, case kept, not starting with `pg_`; anything else raises
  `ValueError`, and so does the first connection when the schema does not exist or the
  role cannot use it. Blob keys do not include it: two ledgers in one database each need
  their own artifact directory or blob prefix. `vestigo.torch`'s `Ledger` and
  `LedgerConfig` take `schema=` beside `dsn=`. (#152)
- `ArtifactStore.install_guards()` puts triggers on a Postgres ledger that refuse, for
  any role and plain SQL alike, a change to anything a `ready` or `superseded` version
  recorded (identity, tenant, provenance hash, transform spec, principal, schema, row
  count, size, creation time, digest, lineage, definition, release, computation key;
  a digest, lineage or definition may still be filled in where empty) or to the bytes it
  reads other than as the store moves them, a move back to `building` or `failed` or a
  pointer made current, deleting a version a retention root holds, and `TRUNCATE` on
  any ledger table that exists. Every store call passes them. A refusal is SQLSTATE
  `09000`; on SQLite the call raises `ValueError`. An install that finds every trigger
  in place takes no table lock, so it can run again after an upgrade whose migration
  rebuilt a table. (#153)

## 0.10.0 - 2026-12-09

### Added

- `garbage_collect` returns `current_bytes` and `recent_bytes` on every pass, dry runs
  included, in `store_bytes`' measure: the bytes no policy may take (current values,
  `spare` ones, and whatever a hold reaches), and the bytes the `min_idle_seconds`
  floor kept, with what those versions keep (a pointer's canonical, a folder's files,
  an id's top version), apart from those. Together they never exceed what stays. A
  store left over `max_bytes` with `current_bytes` under it has `recent_bytes` above
  zero unless versions neither counts stay, such as an `exempt` id's, an id's failed
  top version, or ones no policy chose; the docstring lists them all. (#144)

### Changed

- A version becoming ready (`finalize_artifact`, `finalize_canonical_together`, a
  release's `accept`) whose `content_sha256` and `byte_size` another version of its
  tenant already stores (`ready` or `superseded`, not minted) reads those bytes under
  that one's blob key, recorded in the new `blob_of` column, and its own copy is deleted
  after the commit (a delete that fails there only orphans bytes). The match is checked,
  not trusted: before its transaction the store hashes the version's own bytes and the
  holder's, holding no transaction, and shares only if both hash to the digest, so a
  holder whose bytes are gone, changed or unreadable, or a version whose bytes differ
  from the `content_sha256` it was finalized or accepted with, keeps its own copy; a
  version with nothing equal reads no more than before. A forced rerun that writes the same bytes again, or two outputs holding one
  object, store them once; a later output of one call reads an earlier one's. Sharing changes no writer's lock
  order: it runs after the writer's last wait on a version row or index entry.
  Bytes under a build attempt's key are never read by another version: its signed
  upload URL may still write them. Sharing never makes a writer wait: on Postgres a
  version passes over a holder another writer has locked and keeps its own. Nothing
  else is shared: each version keeps its own lineage, retention and last use, and the
  bytes go with the last version reading them. Every path that deletes a version's
  bytes once the version goes or changes (a delete, a sweep, `cleanup_failed`,
  `delete_attempt_blob`, an import filling a failed row, a finalize) deletes a key only
  once no version reads it. `stats`, `get_usage` and `garbage_collect` count each blob
  key once, and the byte cap evicts the versions reading one key together or not at
  all; a sweep's `deleted_bytes` counts only the blobs it deleted, not ones already
  gone. Migration 23 adds `blob_of` and the indexes `idx_versions_blob_of` and
  `idx_versions_content`. (#143, #147)
  Upgrading: stop every process running an earlier vestigo on a store before the first
  0.10 process opens it. An older writer still running knows nothing of `blob_of` and
  can delete bytes a 0.10 version reads. (#147)
- `finalize_canonical_together` holds sweeps off before its first lock, as every other
  writer that locks a version does: on Postgres it could deadlock with a sweep's batch.
  It and a release's `accept` refuse an output staged twice with `ValueError`. (#143)
- `import_artifact` hashes the bytes it writes and refuses ones whose digest differs
  from the record's `content_sha256` (`ValueError`), and records the digest of a file
  it imports with none. A no-op import rewrites a lost blob only with bytes matching
  the stored version's digest, or any bytes when it records none (`''` or NULL). (#143)
- The byte cap keeps the versions reading a key that a version made ready since the
  sweep's selection reads too: taking them would free nothing. (#148)

### Fixed

- A version a duplicate build overtook, whose canonical is deleted, gets its copy of the
  bytes under a fresh attempt key (`blob_attempt`) rather than its plain one, which the
  duplicate's finalize deletes after its commit: a delete landing between the two left
  the version with no bytes. A delete that refuses, or loses its row to another, deletes
  the copies it made, and a sweep frees the key the version holds as it claims it, not
  as it selected it, so a copy made between the two goes with it. (#143)
- `set_tag`, `delete_tag` and `set_definitions` lock a version or tag row a sweep's
  claim locks and then take another lock, and on Postgres could deadlock with a
  sweep's batch. They, and `retire_ready`, now hold sweeps off before their first
  lock. `set_definitions` updates its versions in sorted order. (#148)
- A sweep's selection counts a requirement of a failed version, as its claim does: a dry
  run named the failed version, and the versions the gap rule kept with it, which the
  sweep then kept, pass after pass. (#148)
- The byte cap goes on past what its gap, pointer, folder and shared-key rules keep back
  to the next least recently used version. It stopped once it had counted enough, so a
  store could stay over `max_bytes` pass after pass with idle versions nothing held. (#148)
- A sweep that raises in a later batch deletes the bytes of the batches it committed
  before raising; their rows were gone, so no later sweep could find them. (#148)
- A release takes only its own tenant's rows: `attach` leaves another tenant's row
  alone, and `create_artifact` and `stage_promotion` refuse a `release_id` of another
  tenant's release (`ValueError`). Accepting it made the other tenant's row current
  under this tenant's release and references. (#149)
- On Postgres a nested store call that ends without committing or rolling back (an
  idempotent `set_alias`, a raise after its lock) rolls back what it took, and only
  that. Its lock or write stayed on the caller's open transaction until that ended. (#149)
- The ledger's own advisory-lock keys (the sweep's, the audit's, the schema's, a
  `create_tables` table's, an import staging's, an open build's) start with
  `vestigo/`, which no artifact id may hold and `create_build` and `open_build` refuse
  to start a build id with (`ValueError`). An id such as `__gc__` took the sweep's key,
  and on Postgres two of its writers deadlocked. An earlier vestigo and 0.10 take
  different keys, so they do not exclude each other: see the upgrade note. (#149)
- `lapse_lease` fences the attempt whose lease it ends, and a release and
  `complete_build(attempt=)` check the fence: a host clock stepped back made the lapsed
  lease live again, and the attempt's release was accepted. (#149)
- A publication id and a minted id are matched whole, and a lineage edge's version only
  as the store writes it, ASCII digits with no leading zero: `x@v=²` raised in every
  sweep's reachability read. (#149)
- `Remote("s3://bucket")`, a bucket with no key and no trailing slash, is refused at
  construction: pinned as one object, it was listed as the whole bucket, and `run`
  failed with an unpack error. The whole bucket is `s3://bucket/`. (#145)
- A run where some ranks sign and others do not does not open: a rank given only
  `verify_key` while rank 0 signed passed the rank agreement, and every save then failed
  on every rank. (#145)
- A graph domain, CGD1 port name or link relation with a trailing newline is refused:
  `$` matched before it, and the name hashed to another node id. (#145)
- An artifact URI's version is ASCII digits with no leading zero, so one string names
  one version: `@v=007` and other scripts' digits parsed as a version. A pinned URI
  whose id holds `@v=`, which `artifact_uri` refuses, parses to None. A `vestigo.torch`
  checkpoint path's step is read likewise: `step-07` named step 7. (#145)

## 0.9.1 - 2026-12-06

### Added

- `adopt_blob_file(..., durable=False)` takes the local store's fsyncs off the adopt: the
  rename (or the copy of a symlink, a hard-linked file or one on another filesystem) and
  the 0600 mode are as before, and nothing is flushed. `sync_blob(artifact_id, version)`
  then fsyncs the blob and its directory, on `BlobStore` and on `ArtifactStore` with a
  build's `attempt`; the object stores are durable on return and their `sync_blob` does
  nothing. `BlobStore.sync_blobs(keys)` flushes several, the local store's directory
  once, and returns the keys whose blob is absent. A `BlobStore` subclass that overrides
  `adopt_blob_file` takes the `durable` keyword. (#141)

### Changed

- `finalize_artifact`, `finalize_canonical_together` and a release's acceptance flush
  each output's bytes (`sync_blobs`) before its row is ready, whoever on this host wrote
  them: an adopt with `durable=False` may have left them unflushed. On the local store
  that is an fsync per output file and one of the directory, cheap when the bytes are
  already on disk; on the object stores nothing. A writer on another host sharing the
  blob directory over a network filesystem syncs its own, which this flush cannot reach.
  The flush opens the file read-only, so a finalize still needs only read access to it. (#141)

## 0.9.0 - 2026-11-27

### Added

- `BlobStore.adopt_blob_file` publishes a complete local file as a blob and consumes it.
  `LocalBlobStore` renames the file into place, so a large output costs an fsync rather
  than a second full write. A symlink, a file with another hard link and a file on another
  filesystem are copied and then unlinked, and the object stores upload the file and
  unlink it. The caller must own the file alone: a writable descriptor still open on it
  could change the blob after it is published. `ArtifactStore.adopt_blob_file` takes a
  build's `attempt`, as `publish_blob_from_path` does. (#118)
- `BuildStore.fail_build(..., attempt=)` fails a build only while it is still that
  attempt's, whether or not its lease is live. (#124)
- `BuildStore.renew_lease(..., attempt=)` renews only while that is still the build's
  attempt, so a fenced attempt's heartbeat cannot renew a successor that shares its
  lease owner. (#129)
- `approve_alias_change` and `reject_alias_change` take `reviewed=`, the change as
  `list_pending_changes` listed it, and refuse when the pending change is no longer that
  request. (#130)
- `BuildStore.lapse_lease(..., attempt=)` and `complete_build(..., attempt=)` act only
  while that is still the build's attempt, as `renew_lease` does; `complete_build` given
  an attempt also refuses one whose lease has lapsed. (#133)
- `SqlDialect.server_time(conn)` reads the database's clock (`clock_timestamp()` on
  Postgres), and `BuildStore.now(conn=None)` returns it unless a clock was injected. (#138)
- `ImportStagingLost`, raised by `stage_import_blob` when a drop took the staging's row
  while its upload was still running; the upload can be retried. (#126)

### Changed

- `renew_lease` takes the build's key and reads the clock under it, as every fence check
  does, so time spent waiting for the key counts against the lease: renew well inside it.
  (#122)
- `create_artifact(release_id=)` and `stage_promotion` raise `ValueError` for a release
  that does not exist or has settled. (#123)
- `delete_artifact` raises `ValueError` for a version a pending alias change targets,
  as it does for a published or held one, until the change is rejected. (#128)
- Schema 21: `import_staging` is keyed by tenant, digest and a token naming each upload's
  own blob key, and records whether the upload is under way, ready or ending. A row from
  before keeps the shared key. Stop writers for the upgrade. (#126)
- `finalize_artifact`, `finalize_and_set_name` and `finalize_canonical_together` raise
  `ValueError` for a row with no stored bytes, which stays `building`. Given a digest,
  finalize costs one existence check on the blob store. (#136)
- `cleanup_failed` spares a failed version a required edge names, and on Postgres each of
  its batches holds the sweep's key exclusively, so writers that create a hold wait for a
  batch, which is bounded in time. (#137)
- On Postgres, lease decisions (claims, attempts, renewals, lapses, release prepare and
  accept, `vestigo.torch`'s fences and `collect`, the zombie sweep's live-lease check)
  read the database's clock, so hosts' clocks need not agree for leases. `clock=` on
  `BuildStore` and `ReleaseStore` defaults to `None`. Age cutoffs and TTLs still read the
  host's clock and are off by its skew. (#138)
- Schema 22: a version number is never handed out twice. The new ledger table
  `artifact_high_water` keeps each id's highest deleted version, and `create_artifact`
  numbers past it. It is in `LEDGER_TABLES`, so a copy carries it; Strata's table
  inventory moves with it. (#139)

### Fixed

- `cleanup_failed` locks each failed row and checks it again before deleting it, so it no
  longer deletes a row an import filled meanwhile, a root placed meanwhile, or a younger
  row at a reused key, and it keeps the id's top failed version so no number is reused.
  (#119)
- An `AssignAuthority` slot goes only to an accepted release or the one being accepted.
  (#120)
- `require` and `require_many` lock each requirer, so no edge outlives a requirer deleted
  meanwhile. (#121)
- A renewal that read the clock before a lapse no longer revives a lease a fence check
  had already called lapsed. (#122)
- A row staged or copied under a release while the release is accepted or rejected is
  refused instead of left `building` in a settled release, and a copy whose source a
  sweep took meanwhile copies nothing. (#123)
- `vestigo.torch`: a run that lapsed its own lease (a changed input, a closed write
  window) fails its build and placeholder on close; a close retried after a lost reply
  fails the placeholder; `collect` fails a placeholder a failed build left `building`.
  (#124)
- A name or alias move, or deletion, is audited from the target it replaced, though
  another writer moved the pointer meanwhile; a deletion's audit row names the id too.
  (#125)
- A staged import's bytes and its row never part: a restage racing a release or the drop
  of its stale staging keeps its bytes, and an upload that dies is dropped later. (#126)
- `vestigo.torch`'s `collect` reaps a dead derivation that has no unsettled release (an
  open whose reply was lost, a cleanup that failed). (#127)
- `delete_artifact` audits each name it removes, and its name and alias deletions carry
  the target they replaced, as `delete_name` and `delete_alias` do. (#132)
- A promotion's source is held while its bytes copy, so a sweep no longer takes it
  mid-copy. (#134)
- `request_alias_change` reads the alias under the audit lock, so the log never shows a
  request queued for the alias's current target. (#135)

## 0.8.0 - 2026-11-24

### Added

- `BuildStore.open_build` creates an external build of a computation and opens its first
  attempt in one transaction, under a lock keyed on the computation. If a build of the
  computation is already open at that occurrence for that tenant, it returns that build
  and writes nothing. `find_open_build` followed by `create_build` and `open_attempt` ran
  as three transactions, so two processes that both found nothing open could each open a
  build and run the computation twice. (#106)

### Changed

- `vestigo.torch`'s `Ledger.run` opens a new execution through `open_build`. A run that
  loses the race to another resumes the other's execution, as before, but no longer
  leaves a failed build of its own behind. On Postgres the lock it takes is now
  `open-build/<key>`, not `vestigo-torch/<key>`, so a 0.7.0 process and a newer one on
  one store do not serialize their opens: upgrade every process together. (#106)

### Fixed

- `vestigo.torch`'s `Ledger.derive` raises `RuntimeError` when its first attempt does not
  open, as `Ledger.start` does, where it went on to prepare a release the attempt did
  not hold. (#108)
- `vestigo.torch`'s `Ledger.start`, `Ledger.branch` and `Ledger.derive` create a build and
  open its first attempt in one transaction, through `BuildStore.open_build` with the new
  `beside=True`, which skips the check for an open build. A database error between the
  two used to leave a `pending` external build that nothing picks up or sweeps. (#110)
- `vestigo.torch`'s `Ledger.run` starts a new execution when the unfinished one it found
  finishes before its resume, as a run over only finished executions does, where it
  raised `ValueError`. It tries at most 3 opens. (#109)
- `vestigo.torch` fails a new build's placeholder when `open_build` raises. The
  placeholder is committed before the open, so a database error or an interrupt left it
  `building`, and `Ledger.collect` never sweeps a building placeholder no build names.
  The open's own error is the one raised, and a placeholder a committed build targets is
  left alone. (#111)
- `vestigo.torch`'s `Ledger.derive` fails its build and placeholder when preparing its
  release raises, as it does for a failure after it. With no release, nothing tied them
  to anything `Ledger.collect` sweeps, so both stayed `building`. (#112)
- `vestigo.torch`'s `Run.finish` abandons a final release its own attempt left unsettled
  before preparing another, as a checkpoint does. A prepare whose reply was lost left it
  `preparing`, and a retried `finish` was refused as out of order until a resume. (#113)
- `vestigo.torch`'s `Run.finish`, retried after its final release was accepted but the
  reply lost, finds that release and finishes, where it raised `ReleaseRejected` and
  left the run unfinished. A second `finish` likewise returns. (#114)
- `vestigo.torch` treats a release whose accept committed but whose reply was lost as
  accepted: a checkpoint save returns it, `Ledger.derive` returns its bundle and
  `Run.finish` finishes, where each reported a failure for what the ledger had stored.
  Otherwise the release is abandoned as before, and an abandon that raises becomes a
  note on the original error instead of replacing it. (#115)

## 0.7.0 - 2026-11-21

### Changed

- Migration 20 replaces `idx_build_computation` with `idx_build_open` on
  `artifact_builds(computation_key, state, created_at)`. `find_open_build`, and
  `vestigo.torch`'s lookup of a run's unfinished execution, read the open builds of one
  computation, newest first. On the computation key alone the planner took a state
  index instead and walked every open build in the store, and a build whose run died
  stays open so it can be resumed: with 50000 open builds the lookup took 9.6 ms on
  SQLite, and takes 0.006 ms. A store whose `BuildStore` has not made its table yet
  is stamped and gains the index when it does. Afterwards a 0.6.0 process refuses the
  store as newer, so upgrade every process together. (#103)
- `ReleaseStore.collectable_checkpoints` asks of each checkpoint whether `keep` newer
  accepted ones exist, where it counted every later one, so a build's read was
  quadratic in its checkpoints. 20 builds of 1000 checkpoints each took 0.95 s on
  SQLite and 2.0 s on Postgres, and take 0.04 s and 0.2 s; the rows returned are the
  same. (#103)
- On SQLite a store keeps up to 8 connections open between calls and reuses them,
  where every call opened one, set its PRAGMAs and closed it: a lookup on a store
  nobody else had open took 0.7 ms, nearly all of it the connection, and takes 5 µs.
  A closed connection is rolled back, its cursors are closed and its busy handler is
  turned back on before the next call has it, a nested call still gets a connection
  of its own, and a use after `close()` still raises `sqlite3.ProgrammingError`.
  `SqliteDialect.connect()` returns a `StoreConnection` that passes
  `sqlite3.Connection`'s other attributes through to read or call, not a
  `sqlite3.Connection`: it is no context manager and takes no attribute assignment. The connections close on `ArtifactStore.close()` (after
  which each call opens and closes its own, as before), or when the store is collected
  or the process exits, so an unclosed store now holds the database file open, with its
  `-wal` and `-shm` files: close it before deleting or copying the file, which Windows
  refuses while it is open. A forked child opens its own connections. (#104)
- `BuildStore.close()` closes the store's dialect when it made its own (given none),
  and `reset_build_store()` calls it, as `reset_artifact_store()` closes its store: a
  `BuildStore(db_path)` on SQLite now keeps connections open too. A dialect passed in
  is left to whoever made it. (#104)

### Fixed

- `vestigo.torch`: a run's `close()` ends its lease with `lapse_lease`, where it renewed
  the lease to zero seconds, which left it live through that clock reading. A
  `Ledger.resume` in the same reading was refused with "another attempt's lease on it
  is live": on Windows before Python 3.13 the clock ticks every 15.6 ms, and with
  SQLite connections reused a resume now follows a close within one tick. (#104)

## 0.6.0 - 2026-11-14

### Added

- `ArtifactStore.stage_promotion(artifact_id, version, release_id=...)` writes the
  copy `promote_version` writes and leaves it `building` under a release, so a revert
  of several outputs makes them current together in that release's acceptance, fenced
  on its attempt's lease. `promote_version` is now the staged copy finalized on its
  own, unchanged in what it writes. (#100) The release must be an unsettled `final`:
  a copy under a checkpoint would be a current value that `collectable_checkpoints`
  hands a sweep once a newer checkpoint lands. (#101)
- Types for what the public API takes and returns (#82):
  - `vestigo.torch`'s signatures name torch's types: a model is a
    `torch.nn.Module`, an optimizer a `torch.optim.Optimizer`, `checkpointing` a
    `CheckpointManager.Config`.
  - Every public method that returned a bare `dict` returns a `TypedDict`, such
    as `GcResult`, `StoreUsage`, `AuditEntry` or `Ledger.collect`'s `CollectResult`.
  - The whole-store reads take `tenant: str | AllTenants | None`, and
    `ALL_TENANTS`, their default, can be passed.
  - `StoreConnection.execute` binds `SqlValue`s and returns a `StoreCursor` of
    `StoreRow`s.
  - `one(cursor)` returns the row a query must return, and raises `LookupError`
    without one.

### Changed

- `ReleaseStore.accept` rejects a release one of whose outputs' ids already has a
  newer ready or superseded version, raising `ReleaseOvertaken` (a `ReleaseRejected`).
  Accepted, the release left that id at the newer value while its other outputs
  became current, so its outputs were not current together. Each id's versions from
  the output's up are locked in one order first, so on Postgres two acceptances
  crossing on the same ids queue and one of them is rejected. (#101)
- Migration 18 indexes `artifact_versions.superseded_by`. A sweep looked up each row's
  pointers by scanning every version: 20000 versions of one id, each reading the one
  before, held the write lock for 29 s in one go, and 1.7 s with the index; 20000 lone
  versions took 15 s, and 6.4 s. The first writer of this version to open a store
  builds the index under the schema lock, so writes to `artifact_versions` wait for
  it. Afterwards a 0.5.0 process refuses the store as newer, so upgrade every process
  together; until a writer has opened it, a read-only open refuses a store at schema
  17 as older (#81).
- Migration 19 indexes names, aliases and pending alias changes by the version they
  point at (`idx_names_version`, `idx_aliases_version`, `idx_pending_version`, the last
  only for pending moves). A sweep's claim asks them of every chunk of versions, and
  scanned each table every time: with 20000 of each holding other versions, sweeping
  2000 versions took 21 s on SQLite and 23 s on Postgres; with the indexes, under 2 s
  and 7 s. As with migration 18, the first writer of this version to open a store
  builds them under the schema lock, so writes to names, aliases and pending changes
  wait for it (and, on a store at schema 17, for migration 18 too), and every process
  upgrades together (#95).
- On Postgres a sweep batch takes the sweep's key exclusively, and every writer that can
  create a hold (a version, its lineage, a name, an alias or a pending change, a
  pointer, a publication, a root, a required edge, a release's acceptance or operations)
  takes it shared before any other lock, as does `delete_artifact`, whose locks a claim
  takes in an order of its own. No hold lands while a batch claims, as SQLite's write
  lock already ensured, so a claim no longer acts on a reading such a hold made stale.
  Those writers wait for a batch, as on SQLite. A dialect of one's own implements
  `SqlDialect.share_write(conn, key)` (#94).
- A sweep batch ends after 0.25 s as well as after 1000 versions, and claims and
  deletes a group of versions in a fixed number of statements rather than about ten
  per version. On Postgres a 2000-version chain (each version reading the one before,
  one group) held those writers off for 5.3 s and now 0.3 s; with 5000 lone versions a
  writer waits at most 0.36 s (0.41 s before the sweep's key). On SQLite a
  20000-version chain holds the write lock for 0.35 s, from 1.3 s. What holds a version
  is one list, which the selection and the claim both read (#94).
- `publish_artifact` streams the bytes of a version with no recorded digest before it
  locks anything, not under the version's lock (on SQLite, the write lock) and the
  sweep's key (#94).

### Fixed

- Several processes opening a new SQLite ledger together through `BuildStore` or
  `create_tables` no longer fail with "database is locked" at the switch to WAL:
  `SqliteDialect.connect` waits out the process making the file, as only
  `ArtifactStore` did (#80).
- A SQLite ledger whose 0.4.0 first boot was killed part way is repaired on open: the
  versions' indexes and the name pointers' table, when the boot died inside its first
  script, and the index of one active publication per version, when it died after the
  stamp, revoking all but the oldest live link as migration 10 does. A read-only open
  refuses such a ledger with `StoreSchemaMismatch` (#80).
- `finalize_and_set_name` that another process finalized first, into a pointer at
  another id, returns that canonical and names it, as a retry does; it returned the
  pointer row and set no name. A version the other process failed raises `ValueError`
  as for a retry (#83).
- `promote_version`'s copy names the node that produced its source (`definition_of`);
  it had none, so `versions_lacking_definition` listed it (#83).
- `vestigo.torch`: a rank interrupted (`KeyboardInterrupt`, `SystemExit`) while
  `Run.finish` waits for its save in flight tells the other ranks, which raise it,
  instead of leaving them waiting at the finish until the group's timeout (#83).
- `vestigo.torch`: `Ledger.observations` raises `ValueError` for an id that is no
  execution, a derivation's build included, as `execution` does; for a derivation's build it returned `[]` (#83).
- On Postgres, accepting a release with an `InsertAuditEvent` while a cache hit
  (`find_ready_and_set_name`, `set_name`, `set_alias`, `set_tag`) named the version
  the release supersedes could deadlock, and Postgres aborted one of them:
  `ReleaseStore.accept` took the audit lock before the version rows, the reverse of
  the store's order. It now promotes the outputs, and fails a final release's
  placeholder row (which a `delete_artifact` of the placeholder deadlocked against the
  same way), before it runs the operations (#86).
- On Postgres a sweep no longer deletes a canonical that a duplicate's finalize points
  at while the sweep waits for its row: the claim judged pointers and requirers from a
  snapshot taken before that wait, and the duplicate then read bytes that were gone. A
  lone version is claimed as a group is, its needs read after the claim (#87).
- On Postgres, `ReleaseStore.abandon` during an acceptance of the same release waits
  for it and answers False: it took no lock, settled the release the acceptance had
  read unsettled, answered True, and the acceptance then overwrote it as accepted (#89).
- On Postgres a sweep no longer deletes a version an alias change approved after the
  sweep selected it: the claim's re-check read no pending change and could not see the
  approval's uncommitted alias, and left the alias naming nothing. The re-check reads
  pending alias changes too (#91).
- `publish_artifact`, `finalize_and_set_name` and `retain` answer a version the caller
  cannot write in as missing, with `ArtifactNotFoundError` (a `ValueError`), as
  `set_name`, `set_alias` and `set_tag` do. `publish_artifact` named a ready version's
  owning tenant, and a building one's state, to a caller of another tenant;
  `finalize_and_set_name` with a name answered "belongs to another tenant" where a
  missing version is "not found". A version the caller may name but not publish (a
  tenantless one from a tenant) is still refused with a `ValueError`, not as missing
  (#92).
- On Postgres a hold landing on a version while its sweep batch claimed (a name, an
  alias, a pin) kept that version but not its inputs, which the same batch then took:
  the held version's lineage named versions that were gone. The hold now waits for the
  batch (#94).

## 0.5.0 - 2026-11-08

### Changed

- The README is an overview: what vestigo does, a first example that counts a
  file's words once (the suite runs it), install and the documentation. Every
  module and its exports moved to `docs/api.md` (#77, #79).

### Added

- `vestigo.digests.FileDigests`, the machine's cache of local files' sha256,
  reused while a file's stat holds and torch-free: lookups that never read a file,
  reads of the misses on threads remembered in one write (stopping at the first
  file changed while it was read, with `settled_only`), and `prune`. A digest unused
  for 90 days is forgotten. A cache file that cannot be opened is replaced by memory
  for the instance's life, and a file stamped past the clock is logged once.
  Lookups go in batches, a file named twice is read once, prune compares in SQLite,
  and a closed instance refuses use. `prune(root, seen, walked_at=)` keeps a row
  remembered since the walk began (`walked_at` is the instance's `now()`, read
  before it), as another launch on the same root writes. Verified `Path` inputs
  use it, as Strata's notebook will (#70, #72, #74).
- `SqlDialect.execute_ddl(conn, script)` runs a schema script inside the open
  transaction, never committing it, on either backend: on SQLite `executescript`
  commits first, so `begin_write` before it held nothing. A dialect of one's own
  implements it (#73).

### Fixed

- `ArtifactStore.garbage_collect` no longer leaves a current value missing a version
  it read or requires. Versions that need each other gone first, such as one reading
  or requiring a lower version of its own id, now go together or not at all. Before,
  the sweep could take the input and keep the reader: every time with a requirement
  on a lower version, and when the reader was used mid-sweep otherwise. A cycle of
  requirements through an id's versions (`b@v=1` requires `a@v=1`, `a@v=2` requires
  `b@v=1`) that nothing else holds is now collected; before, it stayed forever (#76).
- When a collectable current value goes, the version its id then resolves to (under a
  failed or building rebuild) holds its inputs, as a current value does; before, they
  could go in the same pass (#76).
- `keep_superseded` counts only versions that stay: a collectable current value the
  sweep takes no longer uses a slot, so `keep_superseded=1` keeps one earlier
  version (#76).
- A digest read while the file's path led elsewhere (a folder swapped aside for one
  holding other bytes, and back, during the read) is no longer remembered as the
  file's: the file opened, not only the name, must hold the stat it was looked up
  by. This holds for `FileDigests` and for verified `Path` inputs. A FIFO put in a
  file's place after a walk's stat raises `OSError` instead of blocking the read (#75).
- `ArtifactStore.garbage_collect` with `collectable`: a version the sweep keeps
  anyway (inside `min_idle_seconds`, or by the gap, pointer or folder rules, or
  used or held during the sweep) holds its inputs again, as a current value does,
  and what it holds no longer counts toward `keep_superseded`. Before, every
  `collectable` version stopped holding its inputs, so a notebook checkpoint the
  idle floor kept could lose the versions it was built from in the same pass. A
  collectable input of a kept collectable reader now stays with it, as do the
  inputs of a current value in both `collectable` and `spare` (#69).
- `ArtifactStore.garbage_collect` deletes a reader before the versions it read, so
  a reader used or held during the sweep still finds its inputs to hold, and a
  collectable version that stays holds them from the next row on, not only from
  the next batch (#69).
- A verified `Path` input holding a file whose name is not UTF-8 resolves; before,
  the digest cache raised `UnicodeEncodeError` (#70). The machine's digest cache no
  longer grows without end: a launch on a directory forgets its files that are gone,
  and a digest unused for 90 days is forgotten (#70).
- Two processes opening one new SQLite ledger at once (the ranks of a torch run)
  no longer fail with `database schema has changed`: its tables and indexes are
  created under the file's write lock, and a new ledger is stamped with its schema
  version in the same transaction, so another process never takes it for an old one
  and replays every migration (#71).
- Two processes opening, at once, a SQLite ledger an older vestigo wrote no longer
  fail with `duplicate column name`: the columns and the `artifact_names` key an
  upgrade adds go in under the write lock, looked for again under it (#73).
- `create_tables` looks for its table again under the lock on SQLite too, so a
  consumer's DDL runs once per database on either backend and needs no
  `IF NOT EXISTS` (#73).
- A first boot of a SQLite ledger killed part way no longer leaves a store stamped
  current without the unique index on active publications, which only a migration
  adds to an existing store: every table and the stamp go in one transaction, as
  on Postgres (#73).

## 0.4.0 - 2026-11-06

Program nodes change (#57, #60), so a torch run started before 0.4.0 starts fresh.
The schema gains `build_attempts.fenced_at`, added to an older database on open (#62).

### Added

- `docs/torch.md` opens with a quick start: `examples/torch/quickstart.py`, a
  complete training script run twice (stopped, then resumed), and what each call
  does; the suite checks the guide's copy is the script (#58).
- `ArtifactStore.list_artifacts` and `ArtifactStore.stats` take
  `exclude_id_prefix`, which leaves out every version whose id starts with it,
  in SQL, so a page is cut and the totals are summed without a consumer's
  bookkeeping rows (a build's placeholder, say). The prefix is literal: `_`
  and `%` match only themselves. `name_count` still counts every name (#59).
- CI tests on macOS and Windows (Python 3.12 and 3.14; the torch job on 3.12) beside
  Linux; the Postgres and object-store tests need Linux containers and skip there.
  A release attests its wheel and sdist, smoke-tests the wheel on all three, and
  attaches the same files to a GitHub release: `gh attestation verify <file> -R
  bearing-research/vestigo` (#67).

### Changed

- `vestigo.torch` records a loss module's public attributes and the digest of
  each tensor in its `state_dict` in the program node, a function loss by its
  qualified name (every function was `builtins.function`), and a
  `functools.partial` with its arguments; a lambda loss is refused. Program
  nodes change, so a run started before resumes nowhere and starts fresh. The
  guide says what goes in `inputs` and `config` (#57).
- A program records a loss module by every module in it (its name there, class and
  public attributes, slots too) beside its tensor digests, so composite losses
  around `nn.CrossEntropyLoss(label_smoothing=0.1)` and `0.3` are two programs; a
  bound method by its function and its object (a module without its tensors); each
  optimizer param group's own settings; a model's extra state by its type; a
  compiled loss as what it compiles. A nested function, or one that captures values
  (a decorator's wrapper), is refused with `ValueError` like a lambda. Program nodes
  change again, so a run started before resumes nowhere and starts fresh (#60).
- An Azure `Remote` input is pinned by ETag: a Put Block List stores any Content-MD5
  it is sent, so a stale MD5 kept the pin while the bytes changed. Rewriting the
  same bytes now names them anew (#60).
- A removed or emptied input, or a `Remote` with no object left, is other bytes and
  lapses the lease, as the guide said; it read as "cannot be read" (#60).
- A save of a step at or below one the attempt accepted raises `ValueError` before
  anything is staged; it returned the earlier release and dropped the new state. A
  hosted run refuses a step again, and a checkpoint a later acceptance of its step
  shadows refuses to load rather than loading the other (#61).
- Every id and name prefix filter is exact about case on SQLite as on Postgres
  (`list_versions_by_id_prefix`, `list_latest_by_id_prefix`, `name_prefix`,
  `exclude_id_prefix`, `versions_lacking_definition(executor=)`, `find_dependents`):
  SQLite's `LIKE` ignored ASCII case. An empty `exclude_id_prefix` excludes nothing;
  an empty prefix to `list_*_by_id_prefix` raises `ValueError` (#62).
- `create_artifact` refuses ids holding `/` or `\`, `..`, or ending in `~` and an
  attempt id, which the blob store refused only once the row existed (#62).
- An attempt a resume or a reclaim took the build from stays fenced, even once its
  successor lapses (`build_attempts.fenced_at`, added to an older database on open)
  (#62).
- `docs/torch.md` documents `writable_seconds`, what an asynchronous save overlaps,
  and what moves a program id (#60, #61, #64).

### Fixed

- `vestigo.torch` saved nothing on Windows: torch-checkpointing hands the storage a
  native path or its `str`, whose backslashes read as one part, so every save refused
  its own checkpoint id. The guide says torch 2.14's `torchrun --master-addr` cannot
  start there (#67).
- An asynchronous `Run.save` returned before torch-checkpointing had copied the
  state, so an `optimizer.step()` right after it could reach the accepted, signed
  checkpoint: a resume continued from weights no step produced. It now returns once
  the state is copied; the write still overlaps training (#61).
- A run past its write window kept renewing its lease while every save was refused,
  so no other process could resume it while the process lived; the renewal now
  lapses the lease and logs, and the refusals name the closed window (#64).
- A failed asynchronous save made `finish` and `close` raise its error again: on one
  rank nothing was released, on several rank 0 raised while the others hung. The
  future alone reports it; `finish` goes on to the final release, and a close error
  no longer replaces the exception a `with` block leaves with (#64).
- Two processes that both found nothing to resume opened two executions of one
  computation; find-or-start is now one write. A final release that failed to land
  held up every retry with `ReleaseOutOfOrder`; it is abandoned (#64).
- vestigo's gloo group ignored the process group's timeout (30 minutes), was never
  destroyed, and a rank lost as the run opened left rank 0 renewing; a non-zero
  rank's read error never reached rank 0. `resume` of another executor's build took
  its lease before refusing it; `HostedRun` wrote beside the host's folder;
  `Run.manager` changed the caller's checkpointing config (#64).
- `derive` from an earlier checkpoint while a later one's derivation was uploading
  made the earlier outputs current; a file output was hashed, then read again to
  upload; a failed derivation's placeholder stayed `building`. `collect` now reaps a
  derivation whose lease ran out (its process died): it abandons the release and
  fails its rows, placeholder and build, freeing the name (#61).
- `collect`: a dry run listed and counted no staged orphans and a real run counted
  their bytes as 0; an observation whose process died stayed `building`; a head set
  to a reserved `vestigo-torch/` name could move another execution's final
  checkpoint into collection; a `resume(from_release=)` did not mark its checkpoint
  used (#61).
- A genuinely signed report put in the manifest's place raised `KeyError`; it is an
  `OSError` refusal. `checked_path` refuses backslashes and drives, which leave the
  folder on Windows. A save and a load open no ledger of their own (10 and 17 per
  checkpoint) and read each accepted checkpoint's files once (#61).
- A program could not be recorded for a model with `get_extra_state`, a
  `torch.compile`d loss, a `__slots__` callable, a sparse buffer, or a NaN or
  infinity in `config` (which also broke rank agreement); each is recorded or raises
  the documented `TypeError`. The digest cache is owner only and closes its
  connection when it cannot open; a stat is trusted only past the racy window;
  `observations` reads only the execution's ids (#60).
- `sweep_zombie_builds` failed the rows of a build whose lease was live, so a torch
  run longer than an hour inside a notebook lost its placeholder and staged files to
  GC (#62).
- `lapse_lease` took no build key, so on Postgres an acceptance past its fence could
  commit after the lapse returned, and the lapse instant itself still counted as
  live (#62).
- A sweep's delete order handled two levels: a requirement chain, or a required
  lower version under its id's top, went over several sweeps while the dry run
  counted it in one (#62).
- `stats(exclude_id_prefix=)` lost the bytes an included copy read from an excluded
  canonical; `objects("")` (a `Remote` at a bucket's root) raised on every object
  store; ADLS Gen2 directory entries listed as objects; an id holding a newline no
  longer round-tripped its URI and a trailing newline parsed; `resume` of the
  attempt's own lapsed lease said another attempt's lease was live (#62).

### Tests and CI

- The suite is warnings-fatal from its config, so CI runs it as `-W error`; the
  torch job runs on Python 3.12 and 3.14; uv is pinned; the release smoke test
  imports `checkpoint_files` and, with the `torch` extra, `vestigo.torch` (#65).
- Tests for every documented refusal that had none (the `torch` and `sign` extras'
  `ImportError`, a missing manifest, the storage's refused `delete`/`rmdir`/`rename`,
  a loss named by a `str`, an unknown `RemoteBlobs` backend, `run` against a live
  lease); `objects()` on MinIO, fake-gcs-server and Azurite in the matrix; weak
  assertions made able to fail; hung ranks and torchrun killed by process group;
  test clients closed (#65).
- The README's API section lists every entry point and links absolutely, for PyPI
  (#65).

## 0.3.1 - 2026-10-29

### Added

- `vestigo.torch.HostedRun(host)`: a run whose execution another system holds,
  such as a Strata cell's server (Investigation 09, T3). `save(step, state)`
  writes the checkpoint with `torch_checkpointing` into a folder the host
  gives and the host publishes it; `restore(state)` loads from the folder the
  host restores. `Host` is the protocol. `vestigo.checkpoint_files` is the
  layout such a checkpoint is recorded in, torch-free for the host:
  `Ledger.load` reads a hosted checkpoint, and a hosted run restores one
  `Ledger.run` wrote (#55).

## 0.3.0 - 2026-10-29

### Added

- `vestigo.torch`, behind a new `torch` extra: PyTorch checkpoints as ledger
  releases (Investigation 09, stages T0 to T2 and T5). A model (class and
  `state_dict` schema under a declared version) and a training program (its
  loss and optimizer, an `impl` edge to the model) are structural nodes; an
  execution is a build keyed by the program, its inputs and the release it
  starts from. `LedgerStorage` is `torch_checkpointing`'s storage over the
  ledger: every file a rank writes is a `building` version created before
  its bytes, on local disk, S3, GCS or Azure, so a crash leaves rows garbage
  collection reaps; each rank reports what it wrote before the barrier, and
  rank 0 makes the step one release under a manifest that requires the
  files, accepted only while the run's attempt holds the lease. Saves are
  synchronous or asynchronous; metadata on SQLite or Postgres. `resume`
  continues an execution in a new attempt and fences the old one, `branch`
  opens a new execution from any accepted release, and loads read accepted
  releases only, each file checked against its digest. A resumed run and a
  branch end on the weights of an uninterrupted one; a crash before
  acceptance leaves an orphan, never an authority; a rank that dies before
  writing leaves no release. The extra pins `torch-checkpointing` 0.1.1
  (#29, #30).
- `Run.observe` records an `ExportedProgram` the run captured as an observed
  implementation (Investigation 09, T6): the PT2 archive as a version of the
  execution, with its archive, schema and opset versions, torch version and
  range constraints, and a declared scope and coverage. No node changes, so
  no definition moves. A stale or finished attempt records nothing, an
  archive that fails to store is failed for cleanup, and the archive goes
  through a temporary file rather than memory. The same program exported
  again by one attempt under one scope and coverage, from example inputs of
  the same shapes, is one version (the example values and the zip's
  timestamps are not compared). `Ledger.observations` lists
  an execution's own records (#31, #32).
- `Ledger.collect(keep=)`, the latest-k policy for checkpoints
  (Investigation 09 §5.6): of each unfinished execution its newest `keep`
  checkpoints and the one its attempt resumed from stay, as do every head,
  the release each unfinished branch starts from, and the checkpoint a
  finished execution ended on, which `finish` now keeps under the reference
  `vestigo-torch/<execution>` (`Ledger.final_checkpoint`). Every other
  checkpoint goes, and so do the files a fenced or ended attempt staged and
  never released; a live attempt's rows stay. `branch` records a use of its
  source, so `min_idle_seconds` spares it until the branch loads (#34).
- `Ledger.derive(from_release, name, outputs)`, derived releases
  (Investigation 09 §5.5): an export or evaluation computed from an accepted
  checkpoint is the final release of a build of its own, keyed by the
  checkpoint's release and the name, its outputs current together. The
  checkpoint is named in each output's spec, not recorded as an input, so a
  head or pin on a derived release keeps only its outputs. The same name
  derived again returns the release already there; `Ledger.derived` finds it,
  also after the checkpoint is collected. A failed derivation fails its rows
  and build; one slower than its lease is still accepted (#36).
- Signed checkpoints, behind a new `sign` extra (`cryptography`):
  `Ledger(signing_key=)` has rank 0 sign each checkpoint's manifest with
  Ed25519 as it accepts it, over the execution, attempt, step, release,
  computation key and every file's id, version, size and digest. A ledger
  with the verify key (`verify_key=`, or a signing ledger's own public half)
  loads a file only once the signature verifies, the manifest names this
  checkpoint and this file as this version, and the bytes match the
  manifest's digest rather than the database's; unsigned or foreign
  checkpoints are refused. torch-checkpointing unpickles what it loads, so a
  writer of both the blob store and the metadata database can no longer
  change what a load deserializes (#38).
- `Ledger.configure(config)`: a `CheckpointManager.Config` over a storage
  that only loads, for a job that holds no run, such as an evaluation or a
  promotion gate. It opens no execution and takes no lease; a save through
  it raises `PermissionError`; with a verify key every load checks the
  signature (#39).
- Verified inputs: a `Path` in a torch run's `inputs` is pinned to its bytes
  (a file's sha256, a directory's over its files' names, sizes and digests)
  in the computation key, where it lives left out. Data changed after a
  crash is another computation, so the run starts fresh instead of resuming
  on it. Rank 0's acceptance of each checkpoint and `finish` rescan the
  files: other bytes, or an added or removed file, raise `InputChanged`,
  release nothing and lapse the lease; a changed stat over the same bytes
  (a chmod, a hardlink, a browser's attribute) is hashed again and passes.
  Every rank and writer carries a fingerprint of the scan, not the file
  list. A directory skips `.DS_Store`, `Thumbs.db`, `desktop.ini` and `._`
  files, and refuses links out of it or to a directory, link loops, special
  files and no files. Digests are cached per machine under
  `VESTIGO_CACHE_DIR` (else the XDG cache), so a relaunch costs a `stat` per
  file; a file whose mtime or ctime is under two seconds old is not cached,
  and the first failed read stops the hashing. `Ledger.resume` takes
  `inputs=`, which an execution with a `Path` input needs. A `str` stays a
  label, taken as given (#46, #47).
- Every rank checks its own copy of a torch run's `Path` inputs: each
  other rank's report records its copy's path and pin as it found them
  after its write (signed with the report), rank 0 checks its own past the
  barrier and records it in the signed manifest, and a step is accepted
  only when every copy has the pinned bytes. Otherwise the save raises
  `InputChanged` naming the rank and path; other bytes lapse the lease, a
  copy that cannot be read fails only that step. No rank raises before the
  barrier. `Checkpoints.configure(config, inputs=)` points a rank at its own
  copy, hashed there and checked against the pin; a changed stat that
  hashes to the pin is remembered, so later saves stat again. The
  distributed example trains on shards passed as a `Path` (#48).
- `vestigo.torch.Remote`: a torch run's input in S3, GCS or Azure, one
  object or every object under a prefix, pinned without a download to what
  its store says names its bytes (S3's ETag; GCS's MD5, a composite's
  generation; Azure's Content-MD5, else its ETag), with its URI, and listed
  again at every rank's check: other names, or an object added or removed,
  fail the save as for a `Path`, and a store that does not answer fails only
  that step. `objects(path)` on `S3BlobStore`, `GCSBlobStore` and
  `AzureBlobStore` lists a key or prefix of the bucket that way; the object
  store error counter has a `list` operation (#49).
- Lineage queries over `vestigo.torch` executions (Investigation 09, T4).
  `Ledger.execution(execution_id)` is the record an execution was started
  from (its program, each input's pin, the checkpoint it branched from) with
  its attempts and the checkpoint each resumed from, and its accepted
  checkpoints by step. `Ledger.executions(of, reading=)` lists the
  executions of a program, or of every program over a model, and those
  reading an input's bytes wherever they are; `Ledger.resumed_from` the
  attempts that continued from a release; `Ledger.descendants` a run's
  branches at any depth, still linked after their checkpoint is collected.
  `BuildStore.builds_of(executor_ref)`, `attempts_of(build_id)` and
  `attempts_resumed_from(release_id)` read the rows they join (#52).
  Attempts are ordered by when they opened, a new `build_attempts.opened_at`
  (double precision on Postgres; older rows sort first), not by their write
  window; `executions(model)` reads one hop of the graph, so no sweep size
  reaches the traversal cap; indexes on `artifact_builds(executor_ref,
  created_at)` and `build_attempts(resumed_from)` reach existing databases;
  `branch.py` prints its lineage (#53).
- `BuildStore.lapse_lease(build_id, lease_owner)` ends a lease for good from
  any thread or process: it clears the owner, so a renewal that read the
  clock first cannot revive it, as one could after a renewal to zero (#47).

### Changed

- Every rank calls `Ledger.run` (and `start`, `branch`, `resume`), as it calls
  `DistributedDataParallel`, and gets its own `Run`. Rank 0 starts or
  resumes the run and holds the lease; every rank first checks that it runs
  what rank 0 runs (model, loss, optimizer, config, `from_release`, input
  names), and a rank that differs, or whose copy of a `Path` input has other
  bytes, raises on every rank before anything trains. Each rank passes its
  own copy's path; one with rank 0's scan is not read again. A synchronous
  `save` returns the step's release on every rank and raises rank 0's
  acceptance error on every rank; `finish` checks every rank's copy and is
  collective. A launcher's `WORLD_SIZE` above 1 with no process group raises.
  `Checkpoints`, `Run.checkpoints`, `Checkpoints.configure(inputs=)` and
  `vestigo.torch.report` are gone from the API: the broadcast and the
  hand-built manager are internal. The distributed example and the guide
  use one code path for every rank (#50).
- A collective run settles before it opens and never waits forever on a save.
  Rank 0 pins the inputs, every rank checks its copies, and only then does
  rank 0 open the run, so a bad copy leaves no failed build. The ranks also
  agree on the save mode, barrier timeout and verify key, and a term that is
  not JSON on one rank raises on all (before any input is hashed, on one
  rank too). Each rank writes through its own ledger and checks it holds the
  run. A save's outcome goes through the process group's store: rank 0 posts
  it, and a rank that reached the barrier after rank 0 gave up raises rank
  0's error instead of waiting forever. The exchanges use a gloo group of
  their own (no GPU needed on NCCL); `finish` gathers to rank 0 only, which
  lists `Remote` inputs once; `configure` takes the rank from the run (#51).
- `vestigo.torch` trains through one call and two methods. `Ledger.run(model,
  optimizer, *, loss, version, inputs, config, from_release, checkpointing)`
  defines the model and program, then resumes the computation's unfinished
  execution or starts one (a branch with `from_release`). The `Run` owns its
  `CheckpointManager`, built from `checkpointing` (synchronous saves by
  default) and closed by `finish` and `close` before the final release and
  before the lease drops. `Run.save(step, state)` saves modules and
  optimizers by their `state_dict` and returns the accepted release (an
  async save's future); `Run.restore(state)` loads them in place and returns
  the saved plain values, or `state` on a fresh start. `Ledger.load(release_id,
  state)` does the same for a job with no run. `Run.configure` and
  `Run.checkpoint_id` are gone (`Run.checkpoints` has both, for other ranks),
  and `restore` no longer returns a checkpoint id (`Ledger.checkpoint_id(
  run.restores_from)`). The guide and examples use the new calls (#45).
- A lapsed lease stays lapsed. `renew_lease` returns False once the lease has
  expired, and `open_attempt` refuses to re-open the attempt it covered, so an
  attempt that stalled past its lease is fenced for good, as one whose build was
  reclaimed is; the build goes on in a new attempt. Before, a stalled attempt
  that nobody had reclaimed renewed and released again, after a release it sent
  in the gap had been rejected. A derivation's lease now lasts its write window
  instead of being renewed after its uploads (#44).

### Documentation

- `docs/ledger.md`, the guide to the ledger: opening one on SQLite or
  Postgres and a blob backend, storing and finding a result by provenance,
  names and aliases, lineage and the structural graph, builds and attempts,
  releases with resume and typed operations, retention. `examples/ledger/`
  has `cache.py` (three steps computed once, named, traced) and
  `releases.py` (checkpoints, a stalled worker fenced by a resume, a head
  moved by compare-and-set, a final release); `tests/test_examples.py` runs
  them (#35).
- `docs/torch.md`, the guide to `vestigo.torch`, and `examples/torch/`: a
  run that stops, resumes in the same execution and records its exported
  forward pass; a branch that fine-tunes from the best epoch; two ranks under
  `torchrun`. The torch job runs the examples (#33).
- Signed checkpoints in `docs/torch.md`: what each check stops (bucket
  writer, bucket and database writer, database-only rollback, key holder),
  a promotion gate end to end, key handling, jobs that only load, every
  refusal message, rotation, and what is not signed. `examples/torch/` gains
  `keys.py` (a key pair, the private half 0600), `train.py --signing-key`,
  `evaluate.py` (a gate that verifies, scores held-out data and ships
  safetensors) and `tamper.py` (a drill that changes a weight and its
  database row, which an unkeyed gate ships and a keyed one refuses) (#39).
- The torch guide's corrections from a review: an export deduplicates only
  within one attempt and one example-input shape; a process killed before
  its first checkpoint leaves its execution resumable; two branches of one
  release share a computation key; retiring checkpoints of an untrusted key;
  and `is not signed` can mean a stripped signature. `keys.py` refuses when
  either key file exists, where it overwrote a lone `verify.key`, and the
  README's `Ledger` signature is complete (#42).

### Fixed

- A signed checkpoint could be a signed forgery. Rank 0 signed the digests it
  read back from each rank's report in the store, so whoever could write the
  bucket while a save was in flight could replace a file and its report's
  digest, and rank 0 signed the forgery. Each rank now signs its own report
  with the digests it computed as it wrote, bound to its execution, attempt,
  step and rank, and rank 0 verifies every report before signing the
  manifest; one that does not verify fails the save (#40).
- A verifying load now takes a checkpoint's files, sizes and digests from its
  signed manifest, not the database: a database writer could shorten a
  file's recorded size, and the loader read a prefix of the signed bytes, or
  hide a signed file by renaming its row. A garbled manifest (not JSON, not
  an object, a signature that is not hex, two manifest rows) is an `OSError`
  refusal rather than an unhandled error (#40).
- An asynchronous save on several ranks could accept a checkpoint missing
  a rank's files: the writer's subprocess read its rank from `RANK` and
  `WORLD_SIZE`, so where the process group was given its rank directly
  (`mp.spawn`) every rank was rank 0 of 1. Each rank's rank and world size
  are now read when it calls `configure` (#41).
- One failed lease renewal (a locked database, a dropped connection) ended
  the renewal thread for good, so every later save was rejected and another
  process could resume the live run; a failure is now logged and retried.
  A finish no longer logs a false "lost execution" (#41).
- A checkpoint release the database left unsettled (its acceptance and its
  abandonment both failed) held up every later checkpoint of the run with
  `ReleaseOutOfOrder`; the attempt now abandons its own unsettled
  checkpoints before preparing the next (#41).
- Saving a step again after a save of it failed midway raised "two ranks
  wrote one file"; the later write of a file now replaces the earlier (#41).
- `branch` and `resume(from_release=)` accepted a final or derived release,
  or a collected checkpoint, and failed only at `restore`; they now refuse
  it before opening anything. `derive` returns an existing derivation even
  once its checkpoint is collected, as documented (#41).
- `collect` left a running attempt's dead saves behind: the files and
  reports of a save whose acceptance failed or was rejected, and the leftover
  files of a step the attempt saved again or saved past. They are now failed
  and collected; the save being written stays (#43).
- `collect` never deleted a failed row: an observation or derivation that
  failed to store, a finished derivation's placeholder, or an orphan an
  earlier pass failed but spared as recently used. It now deletes them, but
  for the placeholder a finished execution's build row names (#43).
- `garbage_collect` took a failed file a failed manifest required only in a
  later pass: its order put a manifest's files after it only when they were
  ready, so the claim refused the file while the manifest stood (#43).
- `derive` from a checkpoint earlier than one the name was already derived
  from made the earlier outputs current again, as did re-deriving one that
  `garbage_collect(keep_superseded=)` had trimmed; it now raises
  `ValueError` (#43).

### Verified

- `vestigo.torch` checkpoints on every object store: one test trains,
  resumes and reloads through `RemoteBlobs` on S3 (MinIO, in place of moto),
  GCS (fake-gcs-server) and Azure (Azurite), so the GCS and Azure paths of
  `RemoteBlobs` and their `BlobSettings` run for the first time. The
  emulators are `conftest.py` fixtures, one container of each per session (#37).

## 0.2.1 - 2026-10-27

### Fixed

- An artifact id may hold `@` again, as a consumer's suffix such as
  `x@iter=3` or `x@variant=a` does; only an empty id or one holding `@v=`
  is refused, by `create_artifact`, `import_artifact` and `artifact_uri`.
  0.2.0 refused every `@` (audit G-5), which broke Strata's loop, fan-out,
  checkpoint and import ids. `parse_artifact_uri` now ends the id at the
  last `@v=`, so such ids read back from a URI, pinned or not (#28).

## 0.2.0 - 2026-10-27

Schema changes, all applied on open: `artifact_builds` gains `dispatch`
(backfilled from the old params mark), `build_attempts` gains `principal`,
and `node_links` is a new table (migration 15), so the table inventory
Strata's contract tests pin grows by one. Migration 16 rebuilds
`idx_node_links_target` and migration 17 keys `retention_roots` by tenant.
Strata moves its pin to this version with its own dispatch, principal, link,
import and tenant changes.

The release also carries every fix from an audit of the whole package at this
version (#23 to #26).

### Added

- `ReleaseStore.bundles_of(build_id, kind=None)`: a build's releases with
  their outputs in one read, what a resume or a prune did as `releases_of`
  plus `bundle` per release (#13, friction log 6).
- `node_links` and `GraphStore.link(node_id, relation, target)`, `links`,
  `linked_from`: a relation between two stored nodes that is inside neither
  identity. `reconstructed_from` (ADR 002 §6.3) is the first: a complete node
  names the historical node rebuilt for rows from before roles were recorded
  (#18, friction log 8).
- `build_attempts.principal`: `open_attempt(principal=)` records who runs an
  attempt, which a resume may make someone other than the build's initiator;
  `AttemptState.principal` reads it back (#17, friction log 7).
- `collectable_checkpoints(keep=k)` spares the newest `k` accepted checkpoints
  of each building build, so a latest-k policy is the same read with a deeper
  bound; `accept` states that an empty `final` release ends a build without a
  product (#15, friction log 5 and 2).
- `ArtifactImportInProgress`, an `ArtifactImportConflict` raised when an import
  meets a version still building at its `id@v` (#26).

### Changed

- **A build's `dispatch` is a column.** `artifact_builds.dispatch` is
  `runner` (offered by `list_runnable_builds`) or `external` (the consumer
  runs it itself); `create_build` takes `dispatch=` and refuses any other
  value. The ledger no longer reads the `_dispatch_mode` mark in `params`;
  a database from before the column backfills it from the mark once, on
  either backend (#12, friction log 11).
- One column list and one row mapper build every `ArtifactVersion` the store
  reads; a new column is one entry in `_VERSION_FIELDS` and one dataclass
  field, pinned equal by a test (#10, friction log 1).
  The build store reads a `BuildState` the same way (#11).
- `versions_lacking_definition` documents that it lists every tenant's
  versions, the read of a store-wide upgrade, with each version's tenant for
  the `set_definitions` call that follows; a test pins it (#9).
- `list_expired_leases` and `reclaim_expired_build` take only
  `dispatch = 'runner'` builds unless passed `dispatch=` (`None` for any) (#23).
- A build row's deletion takes its console chunks; its attempts and releases
  outlive it, and `collectable_checkpoints` still reports its checkpoints
  (#23, #26).
- Object-store writers stage under `BlobStore.staging_dir` (a constructor and
  `from_settings` argument), which `remove_stale_temp_files` sweeps; a store
  over a remote blob store sets it to `artifact_dir/staging` when unset
  (#24, #26).
- The object-store error metric drops the never-recorded `list` operation (#24).
- `idx_node_links_target` covers `(scope, target_node_id, relation)`, so
  `linked_from` without a relation uses it (#25).
- `GraphStore(connect)` no longer takes a dialect (#25).
- `retention_roots` is keyed by tenant: two tenants holding one shared version
  under one holder hold two roots, each its own to list and release (#26).
- `fail_artifact`, `retire_ready` and `record_use` take `tenant` and raise
  `ArtifactNotFoundError` for a missing version or another tenant's (#26).
- `reset_artifact_store` closes the store, and `get_artifact_store` raises
  `ValueError` for a different `artifact_dir` (#26).
- `create_artifact` and `import_artifact` refuse an empty id or one containing
  `@` (#26).
- `set_definitions` returns the number of versions it recorded (#26).
- The suite: Gate 2 is `tests/test_releases.py`, its tests grouped by what they
  prove and run on both backends through a `backend_store` fixture; one
  Postgres container serves the session instead of one per module; helpers live
  in the module that uses them and `conftest.py` holds fixtures only; every
  import is at module level (#21). A test pins the table inventory against a
  fresh database, and the release workflow runs the suite on the tagged commit
  before it builds (#22).

### Fixed

- A missing Azure container is an error on every call, as a missing S3 bucket
  is on a read; it read as an absent blob before, and `blob_exists` used the
  SDK's `exists()`, which answers False to any 404 (#19). The emulator suite
  now asserts on the wire what the fakes asserted: a missing bucket, a refused
  credential and an unreachable endpoint are errors, never absence, on MinIO,
  Azurite and fake-gcs-server (where a missing bucket is the one documented
  exception, the GCS API answering one `NotFound` for both).
- The PostgreSQL row shim accepts a slice, as `sqlite3.Row` does (#9).

From the audit at this version:

Builds and releases (#23):

- A runner can open an attempt on the build it claimed or reclaimed: the
  claim's own `lease_owner` gets through its live lease.
- A new attempt replaces the lease owner, NULL when none is given, so a runner
  that lost the build can no longer renew, fail or complete it.
- Opening a new attempt abandons the other attempts' unsettled releases, so a
  dead attempt's release no longer blocks every later checkpoint.
- `create_build` returns the dispatch it stored.
- `AdvanceReference` to a release that is not an accepted release of the
  tenant fails with `OperationFailed` instead of moving the reference and
  dropping the old head's roots.
- A re-opened attempt keeps the later lease deadline and records a new
  `resumed_from`.
- `attach` refuses a settled release and runs under the build's key.
- `collectable_checkpoints` keeps the checkpoint the current attempt resumed
  from, and reports the checkpoints of a build whose row is gone.
- A rejection after a rollback no longer overwrites a retry's acceptance.
- `accept` sizes outputs before taking the build's key, which on SQLite is the
  database's write lock.
- `formal/README.md` lists only the invariant each unpatched BuildLease
  configuration violates, with counts from a fresh TLC run.

SQL and blob backends (#24):

- A nested Postgres connection is refused while the outer transaction holds an
  advisory lock (`begin_write`), a row lock or an uncommitted write, including
  a write in a data-modifying CTE, so an inner commit or rollback can no longer
  release what the outer holds.
- SQLite connections can be closed or used from another thread, as Postgres
  ones can; a closed Postgres connection raises `RuntimeError` on use, and a
  cross-thread close racing the owner's no longer leaks a pooled connection.
- Postgres rows hash, and compare only to rows, like `sqlite3.Row`.
- Postgres `column_exists` and `schema_exists` look only at the current schema.
- `create_tables` runs its DDL once per database on SQLite too.
- `LocalBlobStore.open_blob_reader` returns None when the blob is deleted
  between its check and its open.
- GCS presigning returns None for workload-identity credentials without
  impersonation instead of raising `AttributeError`.
- S3 and GCS POST policies accept an empty upload.
- A read that fails mid-stream counts as a failed `get` in the object-store
  error metric.

Graph and provenance (#25):

- `parse_transform_spec` reads a stored spec it cannot rebuild (NaN or
  Infinity in params) as unrecorded instead of raising.
- Graph walks on SQLite probe the index once per reached node instead of
  scanning the scope's edges at every step.
- `GraphStore.inputs` reads back a stored role that is not an identifier.
- `put_batch`, `topological_order` and the walks bind at most 500 ids per
  query, so wide graphs no longer hit SQLite's variable limit.
- `artifact_uri` refuses an empty id or one containing `@`, which
  `parse_artifact_uri` would not read back.
- `NodeSpec` refuses a non-`bytes` payload with `ValueError`, and `Traversal`
  refuses `max_nodes` below 0.

Artifact store (#26):

- A duplicate's finalize locks its canonical before pointing at it, and
  `delete_artifact` re-reads pointers under its row lock, so no superseded
  version is left without bytes.
- A hold or use landing on a lower version mid-sweep keeps the id's top
  version, so a version number is never reused.
- On Postgres a pin or publication landing on a version a sweep has claimed
  waits, or is refused, instead of being deleted with it.
- `import_artifact` refuses a ready or superseded record without bytes unless
  the version is already here with its bytes; it fills in a failed row at the
  same `id@v` (`written=True`) and raises `ArtifactImportInProgress` for a
  building one; it checks `state` and that `input_versions` is a JSON object.
- `promote_version` no longer copies `release_id`.
- `set_alias`, `set_tag`, `request_alias_change` and `set_name` lock their
  target, so a concurrent delete cannot leave a dangling pointer; `set_name`
  raises `ArtifactNotFoundError` instead of the driver's foreign-key error.
- A finalize retry on a version a refresh superseded returns it, and two racing
  builds of one id and computation leave the newer one ready.
- On Postgres a use note skips a locked row instead of waiting.
- `cleanup_failed` spares failed versions held by a root or a publication.
- `verify_artifacts` streams the digest of blobs no validator reads, and a spec
  that does not parse no longer aborts it.
- A read-only open creates no directory.

### Verified

- Every TLA+ configuration re-run on the rewritten models; counts and the
  expected violations in `formal/README.md` (#16).

## 0.1.0 - 2026-10-26

First release from its own repository. The package was extracted from
[Strata](https://github.com/bearing-research/strata) under ADR 002
(source-first ledger extraction, Strata #1294 to #1299) and carries that
history. It is versioned on its own from here; Strata pins the version it
was built against.

- **Store.** Immutable versioned artifacts deduplicated by provenance hash,
  with mutable references (compare-and-set, approval), retention roots and
  required edges, and race-safe garbage collection, on SQLite or PostgreSQL.
- **Builds.** A build is an execution with leased, fenced attempts; its
  checkpoint and final releases make a set of staged outputs current
  together, each accepted only once every output's bytes are stored.
- **Graph.** Content-addressed structural nodes (`CGN1`, `CGD1`) record what
  produced a version; traversals are bounded and the ledger never parses a
  node's payload.
- **Blobs.** Local disk, S3, GCS and Azure backends behind one interface,
  with presigned URLs.
- **URIs.** Artifact and name URIs carry a per-process scheme
  (`vestigo.uris.set_uri_scheme`, default `vestigo`); a consumer sets its own
  once at import.
- **Formal models.** TLA+ models of the artifact and build lifecycles with
  the configurations that found and then closed their bugs.

### Fixed before the first release (audit of 2026-10-26)

Store:
- `delete_artifact` of a dedup canonical hands its bytes to every version reading them through `superseded_by`, not only to published or retained ones; a rooted (pinned) version is refused like a published one.
- `promote_version` carries the source's retention edges, `minted`, `computation_key` and `release_id`, and takes a `tenant`; another tenant's id raises `ArtifactIdTaken`.
- A sweep recomputes reachability under the write lock per batch and refuses a candidate with a requirement edge into it, so a hold landing mid-sweep keeps what it reads.
- Two fresh first boots of one SQLite store both succeed: the WAL pragma is retried while another process creates the schema and the fresh stamp runs under the schema lock.
- `import_artifact` losing the provenance race on PostgreSQL returns the holder and drops its attempt blob instead of raising the driver's error.
- Use notes never wait behind a SQLite writer: a lookup returns while a sweep or a long finalize holds the lock.
- `finalize_canonical_together` promotes in a fixed order, so two runs finalizing one computation's outputs in opposite orders both finish on PostgreSQL.
- A retried finalize of a row another id overtook returns that canonical; `set_name` accepts a superseded version; `cleanup_failed` never reuses a version number; `retain` without a tenant records the version's; a read-only open of a missing store raises `StoreSchemaMismatch` and creates nothing; a sweep tolerates an id another sweep removed.
- `set_definitions` takes a `tenant`, checks every node against that scope and writes nothing on an unknown one.
- `promote_version` closes the source blob's reader when it refuses the id or its transaction fails; on an object store that reader is an open response body.

Builds and releases:
- `AssertReferenceRevision` guards the `AdvanceReference` of the same name in the same transaction, so two builds asserting one revision have one winner on PostgreSQL as on SQLite; a first advance is one upsert.
- `accept` rejects a release whose build stopped building under it; `fail_build`, `complete_build`, `start_build`, `update_build_output`, `claim_build` and `reclaim_expired_build` serialize on the build's write key.
- `claim_build` and `reclaim_expired_build` clear the build's attempt, and a lapsed lease fences its attempt until it is renewed, so a reclaimed build's old attempt releases nothing.
- `open_attempt` and `resume` refuse while another attempt's or a runner's lease is live; `accept` raises `ReleaseIncomplete` for a building row staged under the release but not declared; a release's tenant defaults to its build's and a mismatch is refused; `abandon`, `attach` and `mark_prepared` take the calling attempt; `prepare` raises `ReleaseError` for a taken sequence; an `InsertAuditEvent` inside a release holds the audit lock; the release columns are added under the schema lock.

Graph and provenance:
- `GraphStore.inputs` returns ports in the encoders' byte order on every collation; nodes are inserted in id order so two batches sharing nodes cannot deadlock on PostgreSQL.
- `Traversal` refuses `max_depth` below one; `topological_order` refuses a root the store lacks; a non-ASCII port name, a role that is not an identifier after NFKC, a label containing `:`, a negative version in `artifact_uri`, and a `TransformSpec` with non-string keys, non-JSON values or non-finite floats are refused with `ValueError`. No stored hash or encoding changes.

Backends:
- S3 and GCS readers treat only a missing object as absent; access denied, expired credentials and connection errors propagate on every backend's read, exists, size and delete.
- A PostgreSQL connection wrapper is a context manager, releases itself with a warning when dropped unclosed, refuses a nested acquisition over uncommitted writes or a failed transaction, and releases from any thread; pooled connections are checked before they are handed out.
- The local backend fsyncs the directory after placing a blob and reports a lost delete race as absent; the inline GCS key file is written without following a planted symlink; half an S3 key pair is refused.

### Changed
- The S3 and GCS backends run on their clouds' own SDKs, boto3 and google-cloud-storage, in place of PyArrow's filesystems, and the package has no required dependency: `vestigo[s3]` and `vestigo[gcs]` bring each backend's SDK. One client per backend reads, writes and signs, so a role resolves once and its session token signs the URLs, and GCS credentials of any kind `GOOGLE_APPLICATION_CREDENTIALS` accepts (a service-account key, workload identity federation, an authorized user) reach the client directly instead of through that variable. A GCS reader fetches 8 MiB at a time, whatever the caller reads. An upload lands whole or not at all, so a failed overwrite keeps the previous object. A missing object is still absent; any other error is the SDK's (`botocore.exceptions.ClientError`, `google.api_core.exceptions.GoogleAPICallError`) rather than an `OSError`. `GCSBlobStore` without a key, not anonymous and with no Application Default Credentials fails at construction. A custom endpoint is addressed path-style and may be given as `host:port`. `BlobSettings.gcs_default_bucket_location` is gone: the store never creates a bucket.
- `find_dependents` and `list_name_reads` read the whole store when `tenant` is omitted; `tenant=None` is the default tenant, as everywhere else.
- Migration 11, which repaired the first consumer's embedded builds, is a no-op here; the repair is the consumer's.
- The TLA+ models describe the code as it is: the lifecycle model has the `superseded_by` pointer path and a `PointersResolve` invariant, the lease model an `OpenAttempt` action and a fence on the attempt and its lease.

### Added
- `ArtifactStore.versions_of_computation(computation_key, tenant=None)`.
- A README section naming every public entry point; the package docstring lists every module.
- Tests for every fix above, the S3 backend over moto and the GCS and Azure backends over fake clients, every object-store backend against its emulator (MinIO, fake-gcs-server, Azurite) started through Docker like the PostgreSQL suite, the pooled connection lifecycle on a live PostgreSQL, and the build store's attempts, leases and console chunks. `VESTIGO_REQUIRE_DOCKER=1` turns a missing Docker daemon into a failure, as CI sets it.
