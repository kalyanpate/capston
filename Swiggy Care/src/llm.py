from src.rag import retrieve
MIN_SCORE=0.4 # Calibrate against 12 in-scope and 3 out-of-scope questions

def build_prompt(query,chunks,history=''):
    context='\n'.join(f"[{c.get('id','MEMORY')}] {c['text']}" for c in chunks) or 'INSUFFICIENT'
    return f"""Goal: Answer the care question: {query}
Context:
{context}
History: {history}
Constraint: Only use context; cite ID; refuse if insufficient; under 80 words.
Format: Answer text [Pxx] or No policy found for this question.
Example: Q: When is UPI refunded? A: 2 to 3 business days [P02].
Example: Q: Capital of Australia? A: No policy found for this question."""

def mock_llm(prompt):
    context=prompt.split('Context:\n',1)[-1].split('\nHistory:',1)[0]
    if context.startswith('INSUFFICIENT'):return 'No policy found for this question.'
    import re
    m=re.match(r'\[(P\d{2}|MEMORY)\] (.*)',context,re.S)
    if not m:return 'No policy found for this question.'
    first=m.group(2).split('\n[',1)[0]
    return ' '.join(first.split())[:350]+' ['+m.group(1)+']'

def answer(query):
    hits=retrieve(query);chunks=hits if hits and hits[0]['score']>=MIN_SCORE else []
    return mock_llm(build_prompt(query,chunks))
