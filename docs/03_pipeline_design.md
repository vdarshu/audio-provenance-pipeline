# 3. Pipeline design

## Flow

```
 landing zone                 Bronze                   Silver                    Gold
 (local dir or MinIO)         lake/bronze/             lake/silver/              Postgres + lake/gold/
 ───────────────────          ──────────────           ──────────────            ─────────────────────────
 reference/<batch>/   ingest  audio/ (exact copy)  →   features/ (embedding,  →  ref_track, ref_landmark
 vendor/<batch>/     ──────►  manifest/ (sha256,       duration, timings)        fact_screening, dim_batch
                              lineage, licence)        landmarks/ (hash,         vw_batch_compliance
                              quality/ (QC result) ─►  t_offset per file)        reports/*.csv / *.json
                                        │                  (PySpark)             approved/  quarantine/
                                        └─ QC fail: kept in Bronze, excluded downstream
```

Two Airflow DAGs drive it:

| DAG | Trigger | Steps |
|---|---|---|
| `reference_library_build` | manual | prepare_landing → per source: ingest → validate → silver → load_reference_library |
| `vendor_batch_screening` | every 30 min (or manual with `batch_id`) | pick_batch → ingest → validate → silver → screen_against_reference → evaluate_if_ground_truth |

Every stage is also a plain CLI (`python -m pipeline.<stage> --batch-id ...`), so it can be run and debugged without Airflow. Airflow calls those same commands.

## Layers

**Bronze (`pipeline/ingest.py`, `pipeline/validate.py`)**
Byte-for-byte copy of the delivery plus a manifest: `file_id` (stable hash of batch + path), SHA-256, size, format, source, licence, ingest time. Bronze is never modified. The validation step adds a quality table with one row per file and a `qc_status` / `qc_reasons` pair, plus a batch quality report.

Quality rules: supported format, non-empty, decodable, duration 2-900 s, decoded length matches the header (catches truncated downloads), sample rate >= 8 kHz, at most 2 channels, not silent (RMS > -60 dBFS), not an in-batch duplicate, and licence present for reference data. Below 80% valid the whole batch stops.

**Silver (`pipeline/silver_features.py`, `pipeline/fingerprint.py`)**
PySpark job, one task per small group of files (`mapPartitions`). Each file is decoded to 11.025 kHz mono and produces:
- a 72-dimension embedding (MFCC, chroma and spectral-contrast mean/std, each block L2-normalised)
- landmark hashes: spectrogram peaks (at most 12 per second) paired with up to 5 later peaks within ~1.9 s; hash = (f1, f2, Δt) packed into 28 bits, stored with the anchor time

**Gold (`pipeline/gold_reference.py`, `pipeline/gold_screening.py`)**
Postgres tables (schema in `sql/01_lake_schema.sql`):

| Table / view | Grain | Purpose |
|---|---|---|
| `dim_batch` | batch | role, source, licence, landed/ingested/screened times, status |
| `ref_track` | reference file | metadata, licence, `embedding vector(72)` with HNSW cosine index |
| `ref_landmark` | hash occurrence | (hash, track_id, t_offset), B-tree index on hash |
| `fact_screening` | screened vendor file | QC result, best match, votes, offset, embedding similarity, decision, timings, run_id |
| `etl_run_log` | stage run | status, row counts, duration, error, details |
| `vw_batch_compliance` | batch | counts per decision, % clear, p95 latency |
| `vw_top_matched_works` | reference track | how often a protected work turns up in deliveries |

## How a match is decided

For an incoming clip, all of its hashes are looked up in `ref_landmark` and the hits are grouped by (reference track, reference time - clip time). A real copy lines up many hits at a single time difference; chance hits are scattered. The tallest group gives:

- `hash_votes`: the number of aligned hits
- `match_offset_s`: where in the reference track the clip starts, which is useful evidence for legal

**Pitch and tempo search (second pass).** Both common "disguise" edits move spectrogram peaks in a predictable way:

| Edit | Effect on peaks | Correction (`pipeline/fingerprint.py`) |
|---|---|---|
| pitch shift by *s* semitones | every frequency x 2^(s/12), timing unchanged | `unshift_peaks`: divide frequency bins by 2^(s/12) |
| tempo change by rate *r* | every time / *r*, frequencies unchanged | `unstretch_peaks`: multiply frame indices by *r* |

For vendor files, Silver also stores one extra hash set per correction, made from the clip's own peaks with no second decode: pitch ±1 and ±2 semitones, plus tempo rates 0.90, 0.93, 0.95, 0.97, 1.03, 1.05, 1.07 and 1.10. The tempo grid is needed because the real rate is unknown, and the correction has to land within about 1% of it to recover most hits. Gold runs this search whenever the plain lookup is short of a FLAGGED result. It can't wait for a complete miss, because a 5% tempo change often still leaves a REVIEW-level plain match. A variant result is only accepted if it reaches the review band by itself and beats the plain result. The correction used is stored in `fact_screening.match_variant` (`base`, `pitch+1`, `tempo1.05`, ...), which also tells legal *how* the copy was disguised.

`landmark_hashes` is vectorised with NumPy so hashing 13 variants per file costs a few milliseconds. A test checks it gives exactly the same hashes as the original loop, so reference libraries built earlier stay valid.

FLAGGED needs votes >= `MATCH_MIN_VOTES` **and** votes / clip hashes >= `MATCH_MIN_RATIO`. REVIEW is the band below that. A byte-identical copy of an earlier file is always FLAGGED. The pgvector nearest neighbour is recorded alongside as a secondary "sounds similar" signal, but it does not decide, because two different songs in the same genre can have similar embeddings.

The thresholds in `pipeline/config.py` are starting values. `pipeline/evaluate.py` prints an F1 sweep over vote thresholds for each benchmark batch, and the thresholds are re-tuned from that.

## Latency measurement

The first call to librosa's feature functions in a worker process compiles numba code, which takes about 1 s. In the mid-submission this one-off cost landed on whichever file each worker processed first and showed up as multi-second outliers. Each Spark partition now runs a short warm-up before timing starts. `extract_ms` is steady-state work per file, and the cold-start cost is logged separately in `etl_run_log.details.cold_start_ms_max`. A long-running screening service would pay that cost once at start-up.

## Known limitations

- **Combined edits** (pitch shift *and* tempo change on the same clip) aren't searched; each variant corrects one edit. Searching combinations is a config change but multiplies lookups.
- **Outside the search grid**: pitch shifts beyond ±2 semitones and tempo changes beyond ±10% aren't covered. Widening `PITCH_SHIFTS` / `TEMPO_RATES` is a config change, at the cost of more lookups for files that don't match plainly.
- **Speech** has fewer strong spectral peaks than music, so corrected speech copies recover fewer hash hits and are more likely to land in REVIEW than FLAGGED.
- **More variants mean more chances for a coincidental match.** Variant results must reach the review band on their own, which keeps chance hits out of FLAGGED, but a few unrelated clips may land in REVIEW.
- **Scale.** The benchmark runs on a 750-track FMA sample plus LibriSpeech dev-clean. The hash table and lookup query are built for millions of rows, but the full `fma_small` / `fma_medium` run has not been timed yet.

## Changes from the proposal

- **Vector store**: PostgreSQL + pgvector instead of "PostgreSQL / Milvus". One database holds metadata, hashes and vectors, which keeps the stack inside the 40-hour budget.
- **Primary metric**: "accuracy" replaced by F1 and precision, with recall reported per alteration type (see docs/01).
- **Ground truth**: synthetic vendor batches with an answer key, built from held-out data (see docs/02).
- **Since the mid-submission**: pitch and tempo variant search added; hashing vectorised; worker warm-up so latency figures exclude the one-off compile cost; benchmark extended with −2 semitone pitch shifts and 5% tempo changes; a second, independently seeded vendor batch.
