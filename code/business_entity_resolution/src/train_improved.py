"""Train the improved country-aware matcher from the supplied challenge data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from candidates import DiskCandidateIndex
from features import build_features
from features_v2 import add_features as add_text_features
from features_v3 import add_features as add_address_features
from io_utils import find_dataset_root
from learner import _validation_split
from metrics import pair_labels
from streaming_io import sample_reference, sampled_truth


def run(args: argparse.Namespace) -> dict:
    dataset_root=find_dataset_root(Path(args.resource_dir).expanduser().resolve())
    train=dataset_root/"train"
    work_dir=Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True,exist_ok=True)
    model_dir=Path(args.model_dir).expanduser().resolve()
    model_dir.mkdir(parents=True,exist_ok=True)
    config=json.loads(Path(__file__).with_name("selected_config.json").read_text(encoding="utf-8"))

    original_sample=sample_reference(train/"train_source1.tsv",10000)
    _,validation_ids=_validation_split(original_sample)
    original_validation=original_sample.loc[original_sample.entity_id.isin(validation_ids)].reset_index(drop=True)
    fit_sample=sample_reference(train/"train_source1.tsv",args.training_entities,seed=2027)
    fit_sample=fit_sample.loc[~fit_sample.entity_id.isin(validation_ids)].sample(
        frac=1,random_state=2026).reset_index(drop=True)
    reference=pd.concat([fit_sample,original_validation],ignore_index=True)
    truth=sampled_truth(train/"train_ground_truth.tsv",set(reference.entity_id))

    missing=[]
    for start in range(0,len(reference),args.training_chunk):
        stem=f"part_{start:06d}"
        if not (work_dir/(stem+"_features_v3.parquet")).is_file() or not (
            work_dir/(stem+"_candidates.parquet")).is_file():
            missing.append(start)
    if missing:
        index=DiskCandidateIndex([train/"train_source2.tsv",train/"train_source3.tsv"],
            Path(args.index_dir).expanduser().resolve() if args.index_dir else work_dir/"train_index")
        try:
            for start in missing:
                chunk=reference.iloc[start:start+args.training_chunk].reset_index(drop=True)
                pairs,targets=index.query(chunk,max_candidates=args.max_candidates)
                base=build_features(chunk,targets,pairs)
                text=add_text_features(chunk,targets,pairs,base)
                features=add_address_features(chunk,targets,pairs,text)
                stem=f"part_{start:06d}"
                pairs.to_parquet(work_dir/(stem+"_candidates.parquet"))
                features.to_parquet(work_dir/(stem+"_features_v3.parquet"))
                if start%5000==0:
                    print(f"training features: {min(start+args.training_chunk,len(reference)):,}/{len(reference):,}",flush=True)
        finally:
            index.close()
    candidate_files=[work_dir/f"part_{start:06d}_candidates.parquet"
                     for start in range(0,len(reference),args.training_chunk)]
    feature_files=[work_dir/f"part_{start:06d}_features_v3.parquet"
                   for start in range(0,len(reference),args.training_chunk)]
    candidates=pd.concat((pd.read_parquet(p) for p in candidate_files),ignore_index=True)
    features=pd.concat((pd.read_parquet(p) for p in feature_files),ignore_index=True)
    labels=pair_labels(candidates,truth)
    country_map=reference.set_index("entity_id").country
    candidate_country=candidates.source1_entity_id.map(country_map)
    print(f"fitting {len(candidates):,} pairs",flush=True)
    for name in ("generic","India","US"):
        mask=(candidate_country.eq(name).to_numpy() if name!="generic"
              else pd.Series(True,index=candidates.index).to_numpy())
        trees=int(config["selected_trees"][name])
        model=lgb.LGBMClassifier(n_estimators=trees,learning_rate=.035,
            num_leaves=31,max_depth=8,min_child_samples=50,
            colsample_bytree=.9,subsample=.9,subsample_freq=1,
            reg_lambda=3,reg_alpha=.1,objective="binary",
            random_state=2026,n_jobs=4,verbosity=-1)
        model.fit(features.loc[mask],labels[mask])
        model.booster_.save_model(str(model_dir/f"model_{name}.txt"))
        print(f"{name}: {int(mask.sum()):,} pairs, {trees} trees",flush=True)
    report={
        "model":"LightGBM 4.6.0 (MIT)",
        "sampled_train_entities":len(reference),
        "training_candidate_pairs":len(candidates),
        "training_positive_candidates":int(labels.sum()),
        "max_candidates_per_entity":args.max_candidates,
        "feature_columns":list(features.columns),
        "thresholds":config["thresholds"],
        "selected_trees":config["selected_trees"],
        "validation_original_macro_f05":config["validation_original_macro_f05"],
        "validation_second_macro_f05":config["validation_second_macro_f05"],
        "validation_original_entities":config["validation_original_entities"],
        "validation_second_entities":config["validation_second_entities"],
        "enforce_unique_target_assignment":True,
        "text_libraries":"RapidFuzz 3.13.0 (MIT), AnyAscii 0.3.3 (ISC)",
    }
    (model_dir/"model_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-dir",required=True)
    parser.add_argument("--work-dir",required=True)
    parser.add_argument("--model-dir",required=True)
    parser.add_argument("--index-dir")
    parser.add_argument("--training-entities",type=int,default=50000)
    parser.add_argument("--training-chunk",type=int,default=500)
    parser.add_argument("--max-candidates",type=int,default=40)
    run(parser.parse_args())

