import re
import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def clean_text(s):
    s=str(s).lower()
    s=re.sub(r'https?://\S+|www\.\S+',' ',s)
    s=re.sub(r'order\s*#?\s*ord\d+|\bord\d+\b',' ',s)
    s=re.sub(r'[@#][\w]+',' ',s)
    return re.findall(r'[a-z]+',s)

def preprocess(s):
    return ' '.join(w for w in clean_text(s) if w not in ENGLISH_STOP_WORDS)

def tfidf_manual(corpus,doc_index,term):
    import math
    docs=[preprocess(s).split() for s in corpus];t=term.lower()
    if not docs[doc_index]: return 0.0
    df=sum(t in d for d in docs)
    return (docs[doc_index].count(t)/len(docs[doc_index]))*math.log(len(docs)/df) if df else 0.0

def train_tickets(tickets):
    a,b=train_test_split(range(len(tickets)),test_size=.2,stratify=tickets.category,random_state=42)
    model=Pipeline([('tfidf',TfidfVectorizer(preprocessor=preprocess,tokenizer=str.split,token_pattern=None)),('clf',LogisticRegression(max_iter=2000,random_state=42))])
    model.fit(tickets.ticket_text.iloc[a],tickets.category.iloc[a])
    print(classification_report(tickets.category.iloc[b],model.predict(tickets.ticket_text.iloc[b])))
    joblib.dump(model,'models/ticket_tfidf_v1.pkl')
    return model

def classify_ticket(text):
    model=joblib.load('models/ticket_tfidf_v1.pkl');p=model.predict_proba([text])[0]
    i=p.argmax();return str(model.classes_[i]),float(p[i])
