import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
COLS=['orders_last_90d','avg_order_value_inr','customer_tenure_days']
def fit_segments(features, k=3):
    customers=features.groupby('customer_id',as_index=False)[COLS].first()
    scaler=StandardScaler().fit(customers[COLS]); z=scaler.transform(customers[COLS])
    scores=[]
    for n in range(2,7):
        km=KMeans(n_clusters=n,random_state=42,n_init=10).fit(z)
        scores.append({'k':n,'inertia':km.inertia_,'silhouette':silhouette_score(z,km.labels_)})
    model=KMeans(n_clusters=k,random_state=42,n_init=10).fit(z)
    customers['segment']=model.labels_
    return features.merge(customers[['customer_id','segment']],on='customer_id',validate='many_to_one'), customers[['customer_id','segment']], (scaler,model),pd.DataFrame(scores)
