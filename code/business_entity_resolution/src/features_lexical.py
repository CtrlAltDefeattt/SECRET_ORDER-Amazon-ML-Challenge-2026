"""Train-derived token equivalences and inverse-frequency text evidence."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from anyascii import anyascii
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from text_utils import normalize_text


LEXICAL_COLUMNS = [
    f"lex_{field}_{feature}" for field in ("name","address")
    for feature in ("jaccard","source_coverage","target_coverage","min_coverage",
                    "overlap_weight","rarest_shared","source_rarest_present","target_rarest_present",
                    "ratio","sorted_ratio","set_ratio","gram_cosine")
]


def _words(text):
    return normalize_text(text).split()


def _grams(text):
    joined = text.replace(" ", "")
    return set(joined[i:i+3] for i in range(max(0,len(joined)-2)))


def fit_state(reference, target, truth):
    targets=target.set_index('entity_id')
    state={'count':len(reference),'fields':{}}
    for field,column in [('name','business_name'),('address','business_address')]:
        df=Counter()
        gram_df=Counter()
        joint=defaultdict(Counter)
        denominator=Counter()
        source_df=Counter()
        for sid,text in reference[['entity_id',column]].itertuples(index=False,name=None):
            sw=set(_words(text))
            source_df.update(sw)
            df.update(sw)
            gram_df.update(_grams(' '.join(sorted(sw))))
            for tid in truth[sid]:
                if tid not in targets.index:
                    continue
                tw=set(_words(targets.at[tid,column]))
                left=sw-tw
                right=tw-sw
                # Unchanged words are already exact matches. Learn plausible
                # variant spellings/abbreviations from the remaining tokens.
                for variant in right:
                    if not any(c.isalpha() for c in variant) or any(c.isdigit() for c in variant) or len(variant)<2:
                        continue
                    denominator[variant]+=1
                    for canonical in left:
                        if any(c.isalpha() for c in canonical) and not any(c.isdigit() for c in canonical) and len(canonical)>1:
                            similarity=fuzz.ratio(anyascii(variant),anyascii(canonical))/100
                            if similarity>=.48 or (len(variant)<=4 and canonical.startswith(variant)):
                                joint[variant][canonical]+=1
        aliases={}
        for variant,choices in joint.items():
            if denominator[variant]<4:
                continue
            scored=[(count*(.25+fuzz.ratio(anyascii(variant),anyascii(canonical))/100),canonical,count)
                    for canonical,count in choices.items()]
            _,canonical,count=max(scored)
            purity=count/denominator[variant]
            # Map variants toward the prevalent Source 1 spelling only.
            if count>=4 and purity>=.6 and source_df[canonical]>source_df[variant]*2:
                aliases[variant]=canonical
        state['fields'][field]={'df':dict(df),'gram_df':dict(gram_df),'aliases':aliases}
    return state


class LexicalFeatures:
    def __init__(self,state):
        self.state=state
        self.n=state['count']
        self.weights={field:{w:math.log1p(self.n/(v+1)) for w,v in data['df'].items()}
                      for field,data in state['fields'].items()}
        self.gweights={field:{w:math.log1p(self.n/(v+1)) for w,v in data['gram_df'].items()}
                       for field,data in state['fields'].items()}
        self.default=math.log1p(self.n)

    def record(self,text,field):
        aliases=self.state['fields'][field]['aliases']
        words=[aliases.get(w,w) for w in _words(text)]
        normalized=' '.join(words)
        tokens=set(words)
        weighted={w:self.weights[field].get(w,self.default) for w in tokens}
        grams={g:self.gweights[field].get(g,self.default) for g in _grams(normalized)}
        return normalized,weighted,grams,sum(weighted.values()),math.sqrt(sum(x*x for x in grams.values()))

    @staticmethod
    def compare(a,b):
        at,aw,ag,atotal,anorm=a
        bt,bw,bg,btotal,bnorm=b
        overlap=aw.keys()&bw.keys()
        weight=sum(aw[x] for x in overlap)
        union=atotal+btotal-weight
        rare=max((aw[x] for x in overlap),default=0)
        ar=max(aw,key=aw.get) if aw else ''
        br=max(bw,key=bw.get) if bw else ''
        cosine=sum(ag[g]*bg[g] for g in ag.keys()&bg.keys())/(anorm*bnorm) if anorm and bnorm else 0
        return (weight/union if union else 0,weight/atotal if atotal else 0,
                weight/btotal if btotal else 0,weight/min(atotal,btotal) if atotal and btotal else 0,
                weight,rare,float(bool(ar) and ar in bw),float(bool(br) and br in aw),
                fuzz.ratio(at,bt)/100 if at and bt else 0,
                fuzz.token_sort_ratio(at,bt)/100 if at and bt else 0,
                fuzz.token_set_ratio(at,bt)/100 if at and bt else 0,cosine)

    def add(self,reference,target,candidates,base):
        left={sid:(self.record(name,'name'),self.record(address,'address')) for sid,name,address
              in reference[['entity_id','business_name','business_address']].itertuples(index=False,name=None)}
        right={tid:(self.record(name,'name'),self.record(address,'address')) for tid,name,address
               in target[['entity_id','business_name','business_address']].itertuples(index=False,name=None)}
        values=np.empty((len(candidates),len(LEXICAL_COLUMNS)),dtype=np.float32)
        for i,(sid,tid) in enumerate(candidates[['source1_entity_id','candidate_entity_id']].itertuples(index=False,name=None)):
            a,b=left[sid],right[tid]
            values[i]=(*self.compare(a[0],b[0]),*self.compare(a[1],b[1]))
        return pd.concat([base.reset_index(drop=True),pd.DataFrame(values,columns=LEXICAL_COLUMNS)],axis=1)

