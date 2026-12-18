from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'online_shoppers_preprocessing.csv.gz'

def load_split():
    df = pd.read_csv(DATA)
    y = df.pop("Revenue").astype(int)
    X = df.astype("float64")
    groups = pd.util.hash_pandas_object(X,index=False).to_numpy()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train, test = next(cv.split(X,y,groups))
    assert set(groups[train]).isdisjoint(groups[test])
    return X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test], groups[train]
