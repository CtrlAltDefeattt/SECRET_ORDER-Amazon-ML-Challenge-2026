# Amazon ML Challenge 2026 — Methodology and Code Submission

**Team:** SECRET_ORDER  
**Members:** Prajwal Anand Vitkar (Team Lead); Sarthak Shitole  
**Submitted result:** Version 6, exact target completion  
**Public leaderboard score:** approximately **0.947** (as displayed to the team, to three decimal places). This is a public result, not an estimate of the private evaluation score.

## 1. Problem and solution summary

The task is to link a business in Source 1 to all corresponding records in Sources 2 and 3. The test data contain 1,732,544 Source 1 records and 9,969,589 target records. Names and addresses can be abbreviated, misspelled, reordered, transliterated, incomplete, or shared by different businesses. The output may contain zero, one, or multiple target IDs per Source 1 business.

Our pipeline combines **multi-route blocking**, a **country-aware LightGBM pair scorer**, **global target-assignment resolution**, and a **conservative one-hop completion rule**. The final `matching_results.tsv` contains 5,478,936 links; `candidate_pairs.tsv` contains 166,336,354 candidate pairs. Both files in `output/` are the actual Version 6 artifacts; the matching file is byte-identical to our best public leaderboard submission.

```text
Supplied Source 1 and Source 2/3 TSVs
       │
       ├─ normalize text and build a disk-backed target blocking index
       ├─ retrieve bounded candidate sets (US/France: 40; India: 160)
       ├─ compute name, address, number, script, and blocking features
       ├─ score pairs with fitted LightGBM models and country thresholds
       ├─ assign each target to its highest-scoring accepted Source 1 record
       └─ complete an unassigned target only through an unambiguous,
          already accepted target with equal canonical name, address, country
                   │
                   ├─ matching_results.tsv
                   └─ candidate_pairs.tsv (blocking union completion candidates)
```

## 2. Candidate generation / blocking strategy

Comparing every Source 1 row against every target is infeasible. Our target index stores normalized records in a memory-mapped Arrow file and uses sorted, compact 64-bit keys for multiple independent blocking routes. Routes include exact normalized name, exact normalized address, informative name and address tokens, combined name/address keys, address numbers, and address-word or number-pair evidence. Keys are country compatible. Common postings are capped; candidate evidence from several routes is combined into a blocking score. The index retrieves a bounded, ranked set per source record and preserves all Source 1 rows, including rows with no candidates.

We used **40 candidates per US or France source** and an expanded **160 candidates per India source**. India received the wider search because multilingual and irregular name/address variants caused materially more retrieval misses in local work. A 5,000-source local comparison measured a macro F0.5 improvement from approximately 0.95175 to 0.95516 for the tested wide-India/context configuration with the US route fixed; this comparison is local, not a public leaderboard measurement of the complete final system.

The final candidate file is the complete scorer-stage blocking output plus candidates examined by the completion rule. The completion union contributed **365 genuinely new candidate pairs**; most added final links had already been in the original blocking set but fell below the pair-score decision threshold. The final candidate file contains every submitted match.

## 3. Model architecture and feature engineering

The main scorer is gradient-boosted decision trees implemented with **LightGBM**. It uses only fields in the supplied records and the derived blocking evidence. The base representation has approximately **89 pair features**; the India route adds **12 target-context features**. Feature groups include normalized and ASCII-folded name similarity; token, character, and word-order agreement; legal-suffix-aware name comparison; address string and token similarity; exact and conflicting street or unit numbers; name/address agreement jointly; missing-field indicators; and blocking route/score evidence. The context features compare a target with the strongest nearby candidates for the same Source 1 record, helping distinguish a genuinely corresponding name from a different business at a shared address.

The fitted models included in `code/business_entity_resolution/models/` are the ones used for this submission. The US route uses the base US model, the France route uses the base generic model, and India uses the context India model. Country thresholds are **0.68 for US, 0.70 for India, and 0.70 for France**. We have no labeled France examples, so the generic model and France threshold were chosen using the available validation and public feedback; we do not claim a France-specific validation score. The fitted base models use 1,199 trees for US and 2,198 trees for generic; the context India model has 2,119 trees. Model configuration uses a 0.035 learning rate, 31 leaves, depth 8, minimum child sample 50, row/feature subsampling 0.9, and L1/L2 regularization. Included training code and model reports document fitting; the included weights allow direct inference replay without relying on private services.

We accept all candidate links whose pair probability clears the route threshold. When two Source 1 records select the same target, a disk-backed assignment stage keeps the **higher-probability** owner. The two-column output is then written in the challenge format, with each target assigned to at most one Source 1 row.

## 4. Exact target completion

The final step addresses a specific limitation of pairwise scoring: one real business can have multiple target records, while one target variant may score below threshold. We use an **already accepted US or India match** as an anchor and consider only *currently unassigned* target records. Names and addresses are normalized, ASCII-folded using AnyAscii, stripped of legal-name filler words, and compared in canonical sorted form; country must also agree. Both name and address must be nonempty and informative (minimum canonical name length 4, address length 8). Hashes locate candidate groups, then the actual canonical strings are compared to avoid accepting a hash collision.

We add a target only if the canonical name, address, and country match an anchor, the group has at most 100 members, and all previously assigned members of that group belong to the **same** Source 1 record. Ambiguous groups are skipped. This is a **single pass**: newly added targets cannot become new anchors. France is unchanged by this rule. These safeguards are important because a common address alone does not identify a business.

On a 4,000-source pilot the broader rule recovered 21 labeled links and introduced 1 false link. On a separate 4,955-source confirmation sample it recovered 17 labeled links and introduced 1 false link, moving local macro F0.5 from **0.95210746 to 0.95236896** (paired change **+0.00026150**, bootstrap 95% interval approximately **+0.000124 to +0.000430**). The source IDs of those two samples do not overlap, but both were used in other exploratory experiments, and sampled assignment does not reproduce full-population competition. We therefore present these as bounded local checks, not an unbiased private-test estimate. The full test run added **5,419** links across **5,161** Source 1 rows relative to the pre-completion submission.

## 5. Validation, results, and limitations

The version sequence recorded from actual public uploads was 0.946061 for the earlier model, 0.946352 after France threshold adjustment, 0.946475 after the first conservative completion variant, and approximately **0.947** for this final broader completion variant. Only the final Version 6 file is included as `output/matching_results.tsv`.

The challenge matching validator **passed with target-ID existence checks** on all 1,732,544 Source 1 rows. We separately checked that the candidate file preserves the original blocking rows, includes the completion candidates without duplicates, contains all final matches, and has 166,336,354 distinct source-target pairs. We independently reran the packaged completion and candidate-union code on the full test target set, starting from the saved full-test pre-completion model outputs. Both regenerated TSVs matched the submitted files byte for byte. The expected SHA-256 digests are:

| File | SHA-256 |
|---|---|
| `output/matching_results.tsv` | `ae5f51cf8ddc35a66688e29704458e894a46f3d5d07f83029a313b42eb65514f` |
| `output/candidate_pairs.tsv` | `5a6caa16809efc32b95cf9946d4782b1f7d3867e678a0dfe322a38e57ee8c8f9` |

The local candidate retrieval ceiling remained below 0.99 macro F0.5 in examined samples, and public score does not establish private leaderboard performance. We make no claim of a guaranteed rank. We did not use external business registries, maps, web identity searches, leaked labels, or test ground truth. The pipeline uses the challenge data, fitted open-source models, and deterministic processing; it does not use entity-ID patterns as matching evidence.

## 6. Reproduction and included materials

`code/business_entity_resolution/README.md` gives exact commands, data layout, runtime considerations, and integrity checks. All runtime source code is under `code/business_entity_resolution/src/`; pinned dependencies are in `requirements.txt`; fitted model files and fitting reports are under `models/`. The single entry point regenerates the two output TSVs from the supplied challenge files using the packaged models and code. Optional model refitting uses the supplied training labels and is documented separately. Outputs are produced through disk-backed indexes and assignment stores because the full pair universe exceeds ordinary notebook memory.

Independent reproduction checks covered raw-input inference on a small sample and complete full-test replay of the target-completion and candidate-union stages. The provided end-to-end entry point includes hash checks for a full raw-input replay.

