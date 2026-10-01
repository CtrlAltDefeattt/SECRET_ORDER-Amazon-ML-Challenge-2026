# SECRET_ORDER: business entity resolution reproduction

This folder contains the source, pinned Python dependencies, and fitted model files for the `SECRET_ORDER` Amazon ML Challenge 2026 Version 6 submission. It consumes only the organizer-supplied records. The ZIP root also contains the **actual submitted** `output/matching_results.tsv` and `output/candidate_pairs.tsv`.

## Inputs and environment

Extract the organizer's `student_resource.zip` (or equivalent) so the dataset has:

```text
student_resource/dataset/test/test_source1.tsv
student_resource/dataset/test/test_source2.tsv
student_resource/dataset/test/test_source3.tsv
student_resource/dataset/train/train_source1.tsv
student_resource/dataset/train/train_source2.tsv
student_resource/dataset/train/train_source3.tsv
student_resource/dataset/train/train_ground_truth.tsv
```

Use Python 3.11 or 3.12 on a 64-bit machine. Install the exact versions in `requirements.txt`. The inference code uses CPU only; no GPU, AWS service, paid API, external identity database, or network connection is needed after package installation. The full dataset requires substantial disk space for the target index, candidate output, and SQLite assignment; use a large local scratch directory. The output candidate TSV alone is about 2.17 GB before ZIP compression. A full run can take many hours. The pipeline processes Source 1 in chunks, uses a memory-mapped Arrow target store, and keeps target assignments on disk.

## Full end-to-end inference

From this `code/business_entity_resolution` directory:

```bash
python -m venv .venv
# Activate .venv using your shell's standard command.
python -m pip install -r requirements.txt
python src/reproduce.py \
  --data /path/to/student_resource/dataset \
  --scratch /path/to/large_scratch_dir \
  --output /path/to/reproduced_output \
  --source-chunk 250
```

In PowerShell, replace line continuations with backticks or use a single command line. `--data` can point to either `student_resource` or its `dataset` child. Use a **new** scratch directory for a new input dataset; the target index is tied to the exact supplied test files. `--index-dir /path/to/existing_index` can reuse an index created from those same test target files.

The entry point performs these steps in order:

1. Build or reuse the disk-backed Source 2/3 blocking index (`src/candidates.py`, `src/sort_external.py`).
2. Generate up to 40 US/France candidates or 160 expanded India candidates per Source 1 record.
3. Compute pair features (`src/features.py`, `src/features_v2.py`, `src/features_v3.py`; India additionally `src/features_context.py`).
4. Apply the **packaged fitted LightGBM models**, country thresholds, and highest-probability target assignment. Write the pre-completion TSVs to `scratch/baseline/`.
5. Apply the Version 6 exact target-to-target completion rule (`src/target_bridge.py`), union its candidates with the blocking candidate file (`src/union_bridge_candidates.py`), and write both final TSVs to `--output`.
6. Check that the pre-completion matching file and final two TSVs match the expected SHA-256 hashes. The program raises an error if any hash differs.

The optional smoke test runs inference only on the first `N` Source 1 rows and skips full-test completion and final hashes:

```bash
python src/reproduce.py --data /path/to/student_resource/dataset \
  --scratch /path/to/smoke_scratch --output /path/to/smoke_output --limit 10
```

The smoke test still builds the complete target index unless `--index-dir` reuses one. A 10-source smoke test was run successfully with the packaged code and model files against the supplied target index; its first ten candidate rows matched the Version 6 candidate output byte for byte. A subset cannot verify global target assignment because competing Source 1 records may lie outside it.

The **entire completion and candidate-union stage** was also independently replayed on all 9,969,589 supplied test targets, starting from the saved full-test pre-completion model outputs. The packaged `target_bridge.py` regenerated all 5,419 additions and the final matching file; `union_bridge_candidates.py` added 365 new candidate pairs. Both resulting final TSVs matched the submitted file SHA-256 hashes exactly. To repeat this stage when full pre-completion outputs are available:

```bash
python src/target_bridge.py --index-dir /path/to/test_target_index \
  --cache-dir /path/to/new_bridge_cache \
  --baseline /path/to/pre_completion_matching_results.tsv \
  --output-dir /path/to/bridge_output --seed-threshold 0
python src/union_bridge_candidates.py \
  --baseline-candidates /path/to/pre_completion_candidate_pairs.tsv \
  --bridge-pairs /path/to/bridge_output/bridge_candidates.tsv \
  --output /path/to/bridge_output/candidate_pairs.tsv
```

The packaged final TSVs passed validation. Independent replay checks covered a small raw-input inference sample and the complete final completion/union stage. The full raw-input-to-final entry point is provided above with SHA-256 checks; that full path is outside the scope of the independent replay reported here.

## Output integrity

```text
output/matching_results.tsv
  ae5f51cf8ddc35a66688e29704458e894a46f3d5d07f83029a313b42eb65514f
output/candidate_pairs.tsv
  5a6caa16809efc32b95cf9946d4782b1f7d3867e678a0dfe322a38e57ee8c8f9
```

The final matching file has 1,732,544 Source 1 rows and 5,478,936 selected links. The candidate file has the same Source 1 row coverage and 166,336,354 candidate pairs. The organizer's matching validator passed with target-ID existence checks. All final selected links occur in the candidate union.

## Training provenance

`src/train_improved.py`, `src/learner.py`, `src/metrics.py`, and `src/selected_config.json` document base-model training from supplied training records. `src/train_context.py` documents the India model's fitting procedure using 12 additional within-candidate context features and the same supplied labels. Its fitted file is under `models/context/model_India.txt`. The inference entry point uses the included fitted weights, so refitting is **not** required to regenerate this submission. Optional refitting can change floating-point results and is not the exact replay path. The other packaged `models/context/` files record the same experiment but are not selected for this final inference route.

Optional India context retraining (writes a new model to a separate path):

```bash
python src/train_context.py --data /path/to/student_resource/dataset \
  --work /path/to/large_training_scratch \
  --model-out /path/to/refitted_model_India.txt
```

The LightGBM, RapidFuzz, AnyAscii, PyArrow, NumPy, pandas, SciPy, scikit-learn, and XGBoost dependencies are version-pinned. XGBoost is retained for the earlier baseline experiment but is not invoked in Version 6 inference. No target-side external identities, geocoding results, or hidden evaluation labels are used.

