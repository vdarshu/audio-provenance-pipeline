# Audio fingerprinting and plagiarism screening pipeline

Capstone project, Executive PG Program in Data Science (Data Engineering track).

Vendor audio batches are screened before they enter an AI training data lake. Each file is fingerprinted from its spectrogram and matched against a reference library of known, licensed audio. Copies are flagged even when they have been re-encoded, resampled, trimmed or had noise added, which file hashes and metadata checks cannot do.

Copies are also caught when they have been pitch-shifted or sped up: the pipeline undoes those edits on the clip's fingerprint and searches again.

Stack: Python, PySpark, librosa, PostgreSQL 16 + pgvector, Apache Airflow 2.10, Docker Compose (MinIO optional).

Final deliverables (submitted separately): `technical_report.pdf` and `executive_presentation.pptx`.

## Documentation

| Doc | Contents |
|---|---|
| [docs/01_problem_framing_and_slas.md](docs/01_problem_framing_and_slas.md) | Problem, stakeholders, success metrics, data SLAs |
| [docs/02_data_sourcing_and_provenance.md](docs/02_data_sourcing_and_provenance.md) | Datasets, licences, download and checksum record, PII check, how ground truth is built |
| [docs/03_pipeline_design.md](docs/03_pipeline_design.md) | Layers, quality rules, gold data model, match logic, pitch/tempo search, known limitations |

## Repository layout

```
dags/
  reference_library_dag.py     build the reference library from public datasets
  vendor_screening_dag.py      screen new vendor batches every 30 min
pipeline/
  config.py                    paths, thresholds, connection settings (env-overridable)
  landing.py                   landing zone access, local folder or MinIO/S3
  ingest.py                    landing -> Bronze (copy, sha256, manifest, lineage)
  source_metadata.py           FMA / LibriSpeech metadata and licences
  validate.py                  Bronze quality checks and batch quality gate
  fingerprint.py               embeddings + landmark hashes
  silver_features.py           PySpark job: Bronze -> Silver Parquet
  gold_reference.py            load reference library into Postgres
  gold_screening.py            match vendor files, decide, route, report
  evaluate.py                  precision / recall / F1 against ground truth
  db.py                        Postgres helpers and run log
scripts/
  download_datasets.py         download FMA + LibriSpeech, record checksums
  prepare_landing.py           split into reference batches + holdout
  make_vendor_batch.py         build a synthetic vendor batch with an answer key
sql/                           schema (runs on first Postgres start)
docker/                        Airflow image (adds Java, ffmpeg, libsndfile)
tests/                         fingerprint sanity tests
data/  lake/                   created at run time (not in git)
```

## Running it

### 1. Start the stack (Windows: Docker Desktop with the WSL 2 backend, give it at least 8 GB RAM)

```powershell
git clone https://github.com/vdarshu/audio-provenance-pipeline.git
cd audio-provenance-pipeline
docker compose up -d --build
```

Airflow: http://localhost:8080 (admin / admin). The landing zone is the local `data/landing` folder by default.

### 2. Get the data

```powershell
docker compose exec airflow-scheduler python /opt/project/scripts/download_datasets.py --sample 750
```

This fetches about 1 GB into `data/raw/`: 750 genre-balanced FMA tracks plus `tracks.csv`, read straight out of the remote zips, and LibriSpeech `dev-clean`. It writes `data/raw/download_manifest.json` and `data/raw/fma_small_sample_files.csv`.

Drop `--sample` to download the full `fma_small` (7.6 GB in total). If Python's zip extraction fails on the full FMA archive, extract it with 7-Zip into `data/raw/`.

### 3. Build the reference library

In the Airflow UI, unpause and trigger **reference_library_build**. Or run the stages by hand:

```bash
python scripts/prepare_landing.py
for b in ref_fma_small ref_librispeech_dev_clean; do
  python -m pipeline.ingest --role reference --batch-id $b
  python -m pipeline.validate --batch-id $b
  python -m pipeline.silver_features --batch-id $b
  python -m pipeline.gold_reference --batch-id $b
done
```

### 4. Screen a vendor batch

```bash
python scripts/make_vendor_batch.py --batch-id vendor_synth_001 --positives 200 --negatives 150
python scripts/make_vendor_batch.py --batch-id vendor_synth_002 --positives 200 --negatives 150 --seed 11
```

Then unpause **vendor_batch_screening**. It picks up the new batch on its next run, or trigger it with `{"batch_id": "vendor_synth_001"}`. Results:

- `lake/gold/reports/vendor_synth_001_compliance_summary.json`: counts per decision, latency
- `lake/gold/reports/vendor_synth_001_flagged_files.csv`: flagged files with the matched work and its licence
- `lake/gold/reports/vendor_synth_001_evaluation.json`: precision / recall / F1, recall per alteration, threshold sweep
- `lake/approved/` and `lake/quarantine/`: routed audio
- Postgres `audio_lake`: `fact_screening`, `vw_batch_compliance`, `etl_run_log`

### Using MinIO as the landing zone

MinIO is optional and off by default. Its official Docker images were removed from Docker Hub in September 2026, so the MinIO services sit behind a compose profile and their images are configurable (`MINIO_IMAGE`, `MC_IMAGE`). To use it:

```powershell
$env:LANDING_BACKEND="minio"
docker compose --profile minio up -d --build
```

Then upload batches to the `landing` bucket with the same layout (`vendor/<batch_id>/...` plus a `_batch.json`).

### Running without Docker

Needs Python 3.11, Java 17 (for Spark), ffmpeg and a Postgres 16 with pgvector. Then run `pip install -r requirements.txt`, run `sql/*.sql` against an `audio_lake` database, and set `PG_DSN` if it isn't on localhost. Spark on native Windows also needs `winutils.exe`, so Docker or WSL is the easier route.

## Raw data

The datasets are too large for GitHub. The ~1.05 GB working set (750-track FMA sample, `fma_metadata/tracks.csv`, LibriSpeech dev-clean) is shared here:

**Raw dataset (Google Drive): https://drive.google.com/drive/folders/1kmB2tq_oy8RSO1YxH_gHuqJFJT_DZSTA?usp=sharing**

It can also be rebuilt exactly with `scripts/download_datasets.py --sample 750`. The genre-balanced sample uses a fixed seed, and every file is checked against the checksums in `results/provenance/`.

## Submission checklist

| Task | Where |
|---|---|
| Problem framing and data SLAs | `docs/01_problem_framing_and_slas.md` |
| Data sourcing and provenance | `docs/02_...`, `scripts/download_datasets.py`, `results/provenance/` |
| Extraction / ingestion | `pipeline/landing.py`, `pipeline/ingest.py`, `scripts/prepare_landing.py` |
| Raw (Bronze) storage | `lake/bronze/audio`, `lake/bronze/manifest` |
| Quality validation | `pipeline/validate.py`, `results/bronze_quality/` |
| Transformation (Silver) | `pipeline/fingerprint.py`, `pipeline/silver_features.py` |
| Analytical modelling (Gold) | `sql/01_lake_schema.sql`, `pipeline/gold_reference.py`, `pipeline/gold_screening.py` |
| Orchestration | `dags/`, `docker-compose.yml` |
| Evaluation | `pipeline/evaluate.py`, `scripts/make_vendor_batch.py`, `results/gold_reports/` |
| Tests | `tests/test_fingerprint.py` (`python -m pytest -q tests`, 6 tests) |

## Results

Reference library: 3,217 tracks (700 FMA, 2,517 LibriSpeech) and 2.27 M landmark hashes.
Two independently seeded benchmark batches of 356 files each: 200 disguised copies, 150 unseen clips, 6 broken files.

| Metric | Target | vendor_synth_001 | vendor_synth_002 (harder) |
|---|---|---|---|
| F1 (FLAGGED) | >= 0.92 | **0.977** | **0.958** |
| Precision | >= 0.95 | 1.00 | 1.00 |
| Recall (FLAGGED) | per alteration | 0.955 | 0.920 |
| Recall counting REVIEW as caught | - | 0.985 | 0.965 |
| Correct source identified | >= 0.90 | 0.985 | 0.965 |
| QC defects caught | all | 6 / 6 | 6 / 6 |
| Screening latency p95 | < 2 s | 1.85 s | 1.98 s |

Recall is 100% for exact copies, MP3 re-encodes, 8 kHz resampling, 10 s excerpts, gain changes and noise at 20 and 10 dB SNR. The pitch/tempo variant search recovers disguised copies that were all missed before: +1 semitone 62.5-65%, -2 semitones 75%, +5% tempo 69%. Across both batches, 51 copies were FLAGGED only because of it.

**Since the mid-submission** (same batch 001): recall 0.88 to 0.955 and F1 0.936 to 0.977, with precision unchanged at 1.00. The worst-case clip latency dropped from 4.8 s to 2.5 s after a per-worker warm-up.

Evidence is in `results/`: Bronze quality reports, Gold reports and table exports for both batches, provenance files and Airflow screenshots.

## Known limitations and next steps

- Speech under pitch or tempo change matches less strongly than music, so more of it lands in REVIEW.
- Combined pitch + tempo edits, and edits outside +-2 semitones / +-10% tempo, aren't searched.
- p95 latency is just under 2 s, dominated by decoding audio through the Docker bind mount on Windows.
- Next: a warm screening service, a full-scale run on fma_small / fma_medium, and pitch/tempo-invariant hashes.
