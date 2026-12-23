import re
import pandas as pd
from src.predict import predict_one,RISK_THRESHOLD

def get_order_details(order_id):
    """Return selected order details or an error dictionary."""
    if not re.fullmatch(r'ORD\d{6}',str(order_id)):return {'error':'Malformed order ID'}
    df=pd.read_csv('data/processed/orders_clean.csv');match=df[df.order_id.eq(order_id)]
    if match.empty:return {'error':'Order not found'}
    x=match.iloc[0]
    return {'order_id':order_id,'city':x.city,'payment_mode':x.payment_mode,'promised_eta_min':int(x.promised_eta_min),'actual_delivery_min':int(x.actual_delivery_min),'delay_min':int(x.actual_delivery_min-x.promised_eta_min),'order_value_inr':int(x.order_value_inr),'membership_level':x.membership_level}

def check_delay_compensation(order_id):
    """Apply the exact P01 30/60 minute boundaries."""
    d=get_order_details(order_id)
    if 'error' in d:return d
    delay=d['delay_min'];return {'delay_min':delay,'amount_inr':100 if delay>=60 else 50 if delay>=30 else 0,'policy_id':'P01'}

def predict_refund_risk(order_id):
    """Score an existing order using the serialized risk model."""
    d=get_order_details(order_id)
    if 'error' in d:return d
    row=pd.read_csv('data/processed/orders_clean.csv').set_index('order_id').loc[order_id].to_dict()
    row['order_id']=order_id;p=predict_one(row)
    return {'risk_probability':p,'flag':p>=RISK_THRESHOLD}

def search_policy(query):
    """Return the top three policy sections."""
    from src.rag import retrieve
    return {'results':retrieve(query,k=3)}
