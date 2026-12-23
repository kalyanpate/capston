from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from src.predict import predict_one,RISK_THRESHOLD
from src.text import classify_ticket
from src.agent import run_agent
from src.memory import Memory
app=FastAPI(title='Swiggy Care Copilot')
sessions={}
class RiskInput(BaseModel):
    order_id:str;customer_id:str;order_date:str;order_hour:int;city:str;city_tier:str;cuisine_category:str;membership_level:str;payment_mode:str;weather:str;items_count:int=Field(gt=0);order_value_inr:float=Field(gt=0);delivery_distance_km:float;promised_eta_min:float=Field(gt=0);actual_delivery_min:float;restaurant_rating:float;customer_age:float;customer_tenure_days:int;orders_last_90d:int;avg_order_value_inr:float;is_high_value_order:bool
class TicketInput(BaseModel):text:str=Field(min_length=1)
class AskInput(BaseModel):message:str=Field(min_length=1);session_id:str=Field(min_length=1)
@app.get('/health')
def health():return {'status':'ok','model_version':'v2'}
@app.post('/predict-risk')
def risk(payload:RiskInput):
    try:p=predict_one(payload.model_dump());return {'risk_probability':p,'threshold':RISK_THRESHOLD,'flag':p>=RISK_THRESHOLD}
    except Exception as e:raise HTTPException(422,str(e))
@app.post('/triage')
def triage(payload:TicketInput):
    try:c,p=classify_ticket(payload.text);return {'category':c,'confidence':p}
    except Exception as e:raise HTTPException(422,str(e))
@app.post('/ask')
def ask(payload:AskInput):
    try:return run_agent(payload.message,sessions.setdefault(payload.session_id,Memory()))
    except Exception as e:raise HTTPException(422,str(e))
