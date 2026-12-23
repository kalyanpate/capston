from pathlib import Path
from src.data import read_orders,clean_orders,read_tickets
from src.features import build_features
from src.segments import fit_segments
from src.train import train
from src.text import train_tickets

def main():
    Path('data/processed').mkdir(parents=True,exist_ok=True)
    Path('models').mkdir(exist_ok=True)
    clean=clean_orders(read_orders());clean.to_csv('data/processed/orders_clean.csv',index=False)
    features=build_features(clean);features.to_csv('data/processed/orders_features.csv',index=False)
    model,mapping,segmenter,scores=fit_segments(features)
    model.to_csv('data/processed/orders_model.csv',index=False)
    mapping.to_csv('data/processed/customer_segments.csv',index=False)
    import joblib
    joblib.dump(segmenter,'models/segmenter.pkl')
    print('K-means scores:',scores.to_string(index=False))
    print('Model metrics:',train(model))
    train_tickets(read_tickets())
if __name__=='__main__':main()
