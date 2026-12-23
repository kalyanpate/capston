import re
from src.memory import Memory
from src.text import classify_ticket
from src.tools import get_order_details,check_delay_compensation,search_policy,predict_refund_risk
from src.llm import build_prompt,mock_llm

def run_agent(message,session):
    if not isinstance(session,Memory):raise TypeError('session must be Memory')
    if not message or not message.strip():return {'answer':'Please enter a message.','trace':[]}
    raw=re.search(r'\bORD\d+\b',message,re.I)
    if raw and not re.fullmatch(r'ORD\d{6}',raw.group(),re.I):return {'answer':'Please provide a valid six-digit order ID.','trace':[]}
    oid=raw.group().upper() if raw else None
    trace=[]
    def call(name,arg,fn):
        result=fn(arg);trace.append({'thought':'Validate and use relevant care data','action':name,'action_input':arg,'observation':result});return result
    if oid:
        details=call('get_order_details',oid,get_order_details)
        if 'error' in details:return {'answer':'Sorry, I could not find that order. Please check the ID.','trace':trace}
    session.add('user',message)
    category,_=classify_ticket(message)
    if not oid and re.search('late|compensation|delay',message,re.I):oid=session.facts.get('order_id')
    chunks=[]
    if oid:
        if not raw:call('get_order_details',oid,get_order_details)
        comp=call('check_delay_compensation',oid,check_delay_compensation)
        chunks.append({'id':'MEMORY','text':f"Order {oid}: delay {comp['delay_min']} minutes; compensation INR {comp['amount_inr']} under P01."})
    if not oid or re.search('policy|refund|promo|cash|cancel|gold|number|app|fee|how|can',message,re.I):
        hits=call('search_policy',message,search_policy)['results']
        if hits and hits[0]['score']>=0.4:chunks+=hits
    if 'remind me' in message.lower():chunks.insert(0,{'id':'MEMORY','text':str(session.facts)})
    if 'what did i ask earlier' in message.lower():
        recalls=session.recall('change registered mobile number',k=2)
        chunks.insert(0,{'id':'MEMORY','text':str(recalls)})
    ans=mock_llm(build_prompt(message,chunks,str(session.history_for_prompt())))
    session.add('AI',ans)
    return {'answer':ans,'trace':trace}
