from pathlib import Path
import joblib
import pandas as pd
from src.features import build_features
RISK_THRESHOLD=0.3 # Placeholder: replace using Part B threshold cost table

def load_model(version='v2'):
    if version not in ('v1','v2'): raise ValueError('version must be v1 or v2')
    return joblib.load(Path('models')/f'model_{version}.pkl')

def predict_one(order_dict):
    row=pd.DataFrame([order_dict]);row=build_features(row)
    mapping=pd.read_csv('data/processed/customer_segments.csv')
    found=mapping.loc[mapping.customer_id.eq(order_dict['customer_id']),'segment']
    if found.empty: raise ValueError('Unknown customer_id')
    row['segment']=int(found.iloc[0]);row=pd.get_dummies(row,columns=['segment'],dtype=int)
    obj=load_model();x=row.reindex(columns=obj['columns'],fill_value=0)
    return float(obj['pipeline'].predict_proba(x)[0,1])

def predict_batch(input_csv,output_csv):
    df=pd.read_csv(input_csv);prob=[predict_one(r) for r in df.to_dict('records')]
    out=pd.DataFrame({'order_id':df.order_id,'risk_probability':prob,'flag':[p>=RISK_THRESHOLD for p in prob]})
    out.to_csv(output_csv,index=False);return out
