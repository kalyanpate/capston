import re
import numpy as np
from functools import lru_cache
from sentence_transformers import SentenceTransformer
@lru_cache(maxsize=1)
def encoder():return SentenceTransformer('all-MiniLM-L6-v2')
def section_chunks(text):
    return [{'id':m.group(1),'text':m.group(0).strip()} for m in re.finditer(r'(?ms)^## (P\d{2})[^\n]*\n.*?(?=^## P\d{2}|\Z)',text)]
def fixed_chunks(text,size=200):return [text[i:i+size] for i in range(0,len(text),size)]
def cosine_sim(a,b):
    a=np.asarray(a);b=np.asarray(b);return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))) if np.linalg.norm(a)*np.linalg.norm(b) else 0.0
def build_store():
    from pathlib import Path
    import json
    chunks=section_chunks(Path('data/raw/policies.md').read_text())
    vectors=encoder().encode([c['text'] for c in chunks]);assert vectors.shape[1]==384
    Path('data/processed').mkdir(exist_ok=True)
    Path('data/processed/policy_store.json').write_text(json.dumps([dict(c,vector=v.tolist()) for c,v in zip(chunks,vectors)]))
def retrieve(query,k=3,store='data/processed/policy_store.json'):
    import json
    from pathlib import Path
    if not Path(store).exists():build_store()
    entries=json.loads(Path(store).read_text());v=encoder().encode(query)
    return sorted([{'id':e['id'],'text':e['text'],'score':cosine_sim(v,e['vector'])} for e in entries],key=lambda x:x['score'],reverse=True)[:k]
