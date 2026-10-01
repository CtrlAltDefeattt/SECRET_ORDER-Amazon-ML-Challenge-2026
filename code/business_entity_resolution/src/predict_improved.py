"""Apply the stronger fitted matcher to every Source 1 test record."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np

from candidates import DiskCandidateIndex
from features import build_features
from features_v2 import add_features as add_text_features
from features_v3 import add_features as add_address_features
from io_utils import find_dataset_root
from streaming_io import UniqueTargetSink, list_writer, source_chunks, write_candidate_chunk


def run(args: argparse.Namespace) -> dict:
    started=time.monotonic()
    dataset_root=find_dataset_root(Path(args.resource_dir).expanduser().resolve())
    source_path=dataset_root/"test"/"test_source1.tsv"
    target_paths=[dataset_root/"test"/"test_source2.tsv",dataset_root/"test"/"test_source3.tsv"]
    output_dir=Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True,exist_ok=True)
    work_dir=Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True,exist_ok=True)
    model_dir=Path(args.model_dir).expanduser().resolve()
    config=json.loads((model_dir/"model_report.json").read_text(encoding="utf-8"))
    model_names=["generic","India","US"]
    models={name:lgb.Booster(model_file=str(model_dir/f"model_{name}.txt")) for name in model_names}
    feature_columns=config["feature_columns"]
    thresholds=config["thresholds"]
    index=DiskCandidateIndex(target_paths,
        Path(args.index_dir).expanduser().resolve() if args.index_dir else work_dir/"test_index")
    candidate_handle,candidate_writer=list_writer(output_dir/"candidate_pairs.tsv",
        ["source1_entity_id","candidate_entity_ids"])
    sink=UniqueTargetSink(work_dir/"best_predictions.sqlite")
    counts={"test_entities":0,"test_candidate_pairs":0,"test_raw_predicted_pairs":0}
    try:
        for chunk_no,reference in enumerate(source_chunks(source_path,args.test_chunk),start=1):
            pairs,targets=index.query(reference,max_candidates=args.max_candidates)
            base=build_features(reference,targets,pairs)
            text=add_text_features(reference,targets,pairs,base)
            features=add_address_features(reference,targets,pairs,text)
            if list(features.columns)!=feature_columns:
                raise ValueError("Inference features differ from fitted model features")
            probabilities=np.empty(len(pairs),dtype=np.float32)
            pair_thresholds=np.empty(len(pairs),dtype=np.float32)
            if len(pairs):
                country_map=reference.set_index("entity_id").country.to_dict()
                pair_countries=pairs.source1_entity_id.map(country_map).to_numpy()
                for country in np.unique(pair_countries):
                    mask=pair_countries==country
                    name=country if country in models and country!="generic" else "generic"
                    probabilities[mask]=models[name].predict(features.loc[mask,feature_columns],
                        num_threads=4).astype(np.float32)
                    pair_thresholds[mask]=thresholds.get(country,thresholds["generic"])
            write_candidate_chunk(candidate_writer,reference,pairs)
            sink.add(reference,pairs,probabilities,pair_thresholds)
            counts["test_entities"]+=len(reference)
            counts["test_candidate_pairs"]+=len(pairs)
            counts["test_raw_predicted_pairs"]+=int((probabilities>=pair_thresholds).sum())
            if chunk_no%args.progress_every==0:
                candidate_handle.flush()
                print(f"Test: {counts['test_entities']:,} entities, "
                      f"{counts['test_candidate_pairs']:,} candidates, "
                      f"{counts['test_raw_predicted_pairs']:,} raw predictions, "
                      f"{(time.monotonic()-started)/60:.1f} min",flush=True)
            del reference,pairs,targets,base,text,features,probabilities,pair_thresholds
            gc.collect()
    finally:
        candidate_handle.close()
    counts["test_final_predicted_pairs"]=sink.write_matches(output_dir/"matching_results.tsv")
    sink.close()
    index.close()
    report={**config,**counts,"test_elapsed_seconds":round(time.monotonic()-started,1)}
    (output_dir.parent/"training_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(counts),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-dir",required=True)
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--work-dir",required=True)
    parser.add_argument("--model-dir",required=True)
    parser.add_argument("--index-dir")
    parser.add_argument("--test-chunk",type=int,default=1500)
    parser.add_argument("--max-candidates",type=int,default=40)
    parser.add_argument("--progress-every",type=int,default=40)
    run(parser.parse_args())

