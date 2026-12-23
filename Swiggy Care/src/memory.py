import re
from src.rag import encoder,cosine_sim
MAX_CONTEXT_TOKENS=150
class Memory:
    def __init__(self):self.buffer=[];self.facts={};self.vectors=[]
    def add(self,role,text):
        self.buffer.append({'role':role,'text':text})
        if role=='user':
            m=re.search(r'(?:i am|my name is)\s+([a-z]+)',text,re.I)
            if m:self.facts['name']=m.group(1)
            m=re.search(r'\bfrom\s+([a-z]+)',text,re.I)
            if m:self.facts['city']=m.group(1)
            m=re.search(r'ORD\d{6}',text,re.I)
            if m:self.facts['order_id']=m.group().upper()
            self.vectors.append((len([t for t in self.buffer if t['role']=='user']),text,encoder().encode(text)))
    def history_for_prompt(self):
        out=[];total=0
        for turn in reversed(self.buffer):
            n=len(turn['text'].split())
            if total+n>MAX_CONTEXT_TOKENS:break
            out.append(turn);total+=n
        return list(reversed(out))
    def recall(self,query,k=2):
        v=encoder().encode(query)
        return sorted([{'turn':n,'text':t,'score':cosine_sim(v,e)} for n,t,e in self.vectors],key=lambda x:x['score'],reverse=True)[:k]
