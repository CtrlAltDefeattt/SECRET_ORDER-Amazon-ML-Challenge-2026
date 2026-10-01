# SECRET_ORDER — Amazon ML Challenge 2026

Private project repository for the business entity resolution solution by **Prajwal Anand Vitkar** (team lead) and **Sarthak Shitole**.

The system links each Source 1 business to matching records in Sources 2 and 3. It combines disk-backed multi-route blocking, country-aware LightGBM pair scoring, highest-probability target assignment, and a conservative exact target-completion step. The team's reported public leaderboard result for the final submission was approximately **0.947** (displayed to three decimal places). This is not a private leaderboard result.

## Repository contents

- `Documentation_template.md` — methodology submitted for code review.
- `SECRET_ORDER_Methodology.pdf` — readable copy of the methodology.
- `code/business_entity_resolution/src/` — inference, training, blocking, features, completion, and validation code.
- `code/business_entity_resolution/models/` — fitted model files used by the final inference route.
- `code/business_entity_resolution/requirements.txt` — pinned Python environment.
- `code/business_entity_resolution/README.md` — detailed reproduction instructions.
- `output/README.md` — final artifact hashes and storage note.

The large organizer dataset, candidate TSV, final matching TSV, and submission ZIP are intentionally kept outside Git. The local verified submission archive is `outputs/code_review_2026-10-01/submission_ready/SECRET_ORDER_submission.zip` in the challenge workspace. Its matching file is the one uploaded to the leaderboard. The repository code and included fitted models support regeneration from organizer-provided data; see the detailed README for commands and verification scope.

## Reproduce

```bash
cd code/business_entity_resolution
python -m venv .venv
python -m pip install -r requirements.txt
python src/reproduce.py --data /path/to/student_resource/dataset \
  --scratch /path/to/large_scratch --output /path/to/reproduced_output
```

The full test run requires substantial disk space and time. Use the supplied challenge records only. The methodology records the local validation results and their limits; it does not claim a guaranteed rank.

