import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,classification_report
from pathlib import Path
DROP=['order_id','customer_id','order_date','refund_requested','city','membership_level','distance_band']
def training_matrix(df):
    x=df.drop(columns=DROP,errors='ignore').copy()
    x=pd.get_dummies(x,columns=['segment'],dtype=int)
    return x.select_dtypes(include=['number','bool']).astype(float)
def train(df):
    x=training_matrix(df);y=df.refund_requested
    a,b=train_test_split(range(len(df)),test_size=.2,random_state=42,stratify=y)
    models={
      'logistic':Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('clf',LogisticRegression(max_iter=2000,random_state=42))]),
      'forest':Pipeline([('impute',SimpleImputer(strategy='median')),('clf',RandomForestClassifier(n_estimators=250,min_samples_leaf=3,oob_score=True,random_state=42,n_jobs=-1))])}
    metrics={}
    Path('models').mkdir(exist_ok=True)
    for name,model in models.items():
        model.fit(x.iloc[a],y.iloc[a]);prob=model.predict_proba(x.iloc[b])[:,1]
        metrics[name]={'roc_auc':float(roc_auc_score(y.iloc[b],prob)), 'report':classification_report(y.iloc[b],prob>=.5,output_dict=True)}
        joblib.dump({'pipeline':model,'columns':list(x.columns)},'models/model_v1.pkl' if name=='logistic' else 'models/model_v2.pkl')
    return metrics
