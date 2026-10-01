"""Union bridge candidates into the baseline per-source candidate TSV."""
import argparse,csv,json
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-candidates',type=Path,required=True)
    parser.add_argument('--bridge-pairs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.resolve()==args.baseline_candidates.resolve():
        parser.error('Use a separate output file to preserve the baseline.')
    changes={}
    with args.bridge_pairs.open(encoding='utf-8',newline='') as handle:
        for row in csv.DictReader(handle,delimiter='\t'):
            changes.setdefault(row['source1_entity_id'],set()).add(row['candidate_entity_id'])
    missing=set(changes);rows=added=0
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary=args.output.with_suffix('.tsv.partial')
    with args.baseline_candidates.open(encoding='utf-8',newline='') as src,temporary.open('w',encoding='utf-8',newline='') as dst:
        assert src.readline().rstrip('\r\n')=='source1_entity_id\tcandidate_entity_ids'
        dst.write('source1_entity_id\tcandidate_entity_ids\n')
        for line in src:
            sid,joined=line.rstrip('\r\n').split('\t')
            if sid in changes:
                ids=list(filter(None,joined.split(',')));extra=sorted(changes[sid]-set(ids))
                joined=','.join(ids+extra);added+=len(extra);missing.discard(sid)
            dst.write(sid+'\t'+joined+'\n');rows+=1
    if missing:raise ValueError('Bridge candidates have unknown Source 1 IDs')
    temporary.replace(args.output)
    print(json.dumps({'source_rows':rows,'added_candidate_pairs':added}))

if __name__=='__main__':main()

