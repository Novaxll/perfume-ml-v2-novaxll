import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings('ignore')
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / 'data' / 'Perfumes_dataset.csv'
df = pd.read_csv(DATA_PATH)
df = df[df['brand'] != 'Brand'].dropna(axis=0)

print(df[['brand', 'type', 'category', 'target_audience', 'longevity']].describe(include='all').fillna(''))
