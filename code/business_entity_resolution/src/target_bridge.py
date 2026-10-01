"""Recover unassigned targets by canonical name/address agreement with accepted targets.

Run after base, wide-India, and France-threshold inference. The target Arrow
store is produced by the standard candidate index. Score databases must contain
best(target_id,source1_id,probability). No external identity evidence is used.
The benchmark-size assertions prevent accidental use on incomplete test output.
"""
from pathlib import Path
import argparse,csv,gc,hashlib,json,sqlite3,time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
from anyascii import anyascii
from candidates import _canonical_name,_canonical_address
from text_utils import normalize_text

def canonical(frame,mode='canonical'):
    names=frame.normalized_name
    addresses=frame.normalized_address
    if mode=='sorted_ascii':
        names=names.map(lambda s:normalize_text(anyascii(s)))
        addresses=addresses.map(lambda s:normalize_text(anyascii(s)))
    f=pd.DataFrame({'name':names.map(_canonical_name),
                    'address':addresses.map(_canonical_address),
                    'country':frame.country})
    if mode=='sorted_ascii':f['name']=f.name.map(lambda s:' '.join(sorted(s.split())))
    return f

def load_index(index_dir,cache_dir,mode='sorted_ascii'):
    folder=Path(index_dir)
    store=ipc.open_file(pa.memory_map(str(folder/'target.arrow'),'r')).read_all()
    out=Path(cache_dir);out.mkdir(parents=True,exist_ok=True)
    if not (out/'ready.json').exists():
        keys=np.empty(store.num_rows,dtype=np.uint64)
        valid=np.empty(store.num_rows,dtype=bool)
        start=0
        for batch in store.to_batches(max_chunksize=100000):
            f=canonical(batch.to_pandas(),mode)
            keys[start:start+len(f)]=pd.util.hash_pandas_object(f,index=False).to_numpy()
            valid[start:start+len(f)]=(f.name.str.len().ge(4)&f.address.str.len().ge(8)&f.country.ne('')).to_numpy()
            start+=len(f)
            if start%1000000<100000:print('TARGETS HASHED',start,flush=True)
        docs=np.flatnonzero(valid).astype(np.uint32)
        order=np.argsort(keys[docs],kind='stable');docs=docs[order]
        np.save(out/'keys.npy',keys[docs]);np.save(out/'docs.npy',docs)
        (out/'ready.json').write_text(json.dumps({'rows':store.num_rows,'valid':len(docs),'policy':'canonical name excluding legal stopwords, sorted canonical address, same country; both nonempty; verify strings after hash lookup'}))
        del keys,valid,order;gc.collect()
    return store,np.load(out/'keys.npy',mmap_mode='r'),np.load(out/'docs.npy',mmap_mode='r')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['index-dir','cache-dir','baseline','output-dir']:
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ['base-scores','india-scores']:
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--seed-threshold',type=float,default=.95,
                        help='0.95 for v5; 0 uses all already accepted baseline matches (v6).')
    args=parser.parse_args()
    if not 0<=args.seed_threshold<=1:parser.error('seed threshold must be between zero and one')
    if args.seed_threshold>0 and (args.base_scores is None or args.india_scores is None):
        parser.error('--base-scores and --india-scores are required when --seed-threshold is positive')
    started=time.monotonic();mode='sorted_ascii'
    baseline=args.baseline
    with baseline.open('rb') as f:expected=hashlib.file_digest(f,'sha256').hexdigest()
    store,keys,docs=load_index(args.index_dir,args.cache_dir,mode)
    dup=np.r_[False,keys[1:]==keys[:-1]]|np.r_[keys[:-1]==keys[1:],False]
    dk=np.asarray(keys[dup]);dd=np.asarray(docs[dup]);del dup
    targets=store.take(pa.array(dd)).to_pandas()
    fields=canonical(targets,mode)
    fields['target']=targets.entity_id.to_numpy();fields['key']=dk
    lookup={t:i for i,t in enumerate(fields.target)}
    owners=np.full(len(fields),-1,dtype=np.int32);sourceids=[]
    nlinks=0
    with baseline.open(encoding='utf-8',newline='') as handle:
        for i,row in enumerate(csv.DictReader(handle,delimiter='\t')):
            sourceids.append(row['source1_entity_id'])
            for tid in filter(None,row['matched_entity_ids'].split(',')):
                nlinks+=1
                pos=lookup.get(tid)
                if pos is not None:
                    assert owners[pos]==-1
                    owners[pos]=i
    assert len(sourceids)==1732544 and nlinks==5473517
    seeds=np.zeros(len(fields),dtype=bool)
    country=fields.country.to_numpy()
    if args.seed_threshold==0:
        seeds=(owners>=0)&np.isin(country,['US','India'])
    else:
        for relative,route_country in [(args.base_scores,'US'),(args.india_scores,'India')]:
            db=relative
            with sqlite3.connect(f'file:{db.as_posix()}?mode=ro',uri=True) as conn:
                for tid,sid in conn.execute('SELECT target_id,source1_id FROM best WHERE probability >= ?', (args.seed_threshold,)):
                    pos=lookup.get(tid)
                    if pos is not None and country[pos]==route_country and owners[pos]>=0 and sourceids[owners[pos]]==sid:
                        seeds[pos]=True
    print('DUPLICATE TARGETS',len(fields),'SEEDS',int(seeds.sum()),'seconds',round(time.monotonic()-started,1),flush=True)
    # Hash narrows the search; string columns are also grouping keys, eliminating collisions.
    fields['owner']=owners;fields['seed']=seeds
    eligible_keys=np.intersect1d(dk[seeds],dk[owners<0])
    fields=fields.loc[fields.key.isin(eligible_keys)]
    additions=[];candidates=[];ambiguous=oversize=0
    for _,group in fields.groupby(['key','name','address','country'],sort=False):
        if not group.seed.any():continue
        if len(group)>100:oversize+=1;continue
        unassigned=group.loc[group.owner.lt(0),'target'].tolist()
        for seed_owner in group.loc[group.seed,'owner'].unique():
            candidates.extend((sourceids[int(seed_owner)],tid) for tid in unassigned)
        known=group.loc[group.owner.ge(0),'owner'].unique()
        if len(known)!=1:ambiguous+=1;continue
        owner=int(known[0]);sid=sourceids[owner]
        for tid in group.loc[group.owner.lt(0),'target']:
            additions.append((sid,tid))
    added=pd.DataFrame(additions,columns=['source1_entity_id','candidate_entity_id'])
    assert added.candidate_entity_id.is_unique
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    added.to_csv(out/'added_candidate_pairs.tsv',sep='\t',index=False)
    pd.DataFrame(candidates,columns=['source1_entity_id','candidate_entity_id']).drop_duplicates().to_csv(out/'bridge_candidates.tsv',sep='\t',index=False)
    changes={s:sorted(g.candidate_entity_id) for s,g in added.groupby('source1_entity_id')}
    destination=out/'matching_results.tsv';tmp=out/'matching_results.tsv.partial'
    n=changed=total=0
    with baseline.open(encoding='utf-8',newline='') as src,tmp.open('w',encoding='utf-8',newline='') as dst:
        reader=csv.DictReader(src,delimiter='\t');writer=csv.writer(dst,delimiter='\t',lineterminator='\n')
        writer.writerow(['source1_entity_id','matched_entity_ids'])
        for row in reader:
            sid=row['source1_entity_id'];old=list(filter(None,row['matched_entity_ids'].split(',')))
            extra=changes.get(sid,[]);assert not(set(old)&set(extra))
            writer.writerow([sid,','.join(old+extra)])
            n+=1;changed+=bool(extra);total+=len(old)+len(extra)
    assert n==1732544 and total==5473517+len(added)
    tmp.replace(destination)
    with destination.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    report={'status':'PASS structural and assignment audit; candidate union must be assembled for final package',
        'mode':mode,'seed_threshold':args.seed_threshold,'source_rows':n,'added_links':len(added),'changed_rows':changed,'predicted_links':total,
        'ambiguous_groups_skipped':ambiguous,'oversize_groups_skipped':oversize,
        'sha256':digest,'baseline_sha256':expected,'elapsed_s':time.monotonic()-started,
        'unchanged_countries':['France'],'public_score':'unknown','local_confirmation':'See packaged validation reports',
        'rule':f'Add previously unassigned target through an accepted baseline target with probability >= {args.seed_threshold}, equal canonical name, address, and country; skip groups assigned to multiple sources. One hop only.'}
    (out/'validation_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()

