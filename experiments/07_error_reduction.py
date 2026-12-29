import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings('ignore')
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / 'data' / 'Perfumes_dataset.csv'
MODEL_PATH = ROOT_DIR / 'model.pkl'
df = pd.read_csv(DATA_PATH)
df = df[df['brand'] != 'Brand'].dropna(axis=0)

longevity_map = {'Light': 3, 'Medium': 6, 'Strong': 9, 'Very Strong': 12}
df['y'] = df['longevity'].map(longevity_map).fillna(6)

X = pd.get_dummies(df[['brand', 'type', 'category', 'target_audience']], drop_first=True)
y = df['y']
mean_y = y.mean()

train_X, val_X, train_y, val_y = train_test_split(X, y, test_size=0.2, random_state=0)

progression = []
nodes = [5, 15, 30, 75, 150]
base_mae = None
best_model = None

for step, n in enumerate(nodes, start=1):
    m = DecisionTreeRegressor(max_leaf_nodes=n, random_state=1)
    m.fit(train_X, train_y)
    mae = mean_absolute_error(val_y, m.predict(val_X))
    if base_mae is None:
        base_mae = mae
    reduction = ((base_mae - mae) / base_mae) * 100
    err_pct = (mae / mean_y) * 100
    progression.append({
        'Step': step,
        'Config': f'max_leaf_nodes={n}',
        'MAE_Hours': round(mae, 4),
        'Error_Pct': f"{err_pct:.2f}%",
        'Error_Reduction': f"-{reduction:.2f}%"
    })
    best_model = m

print(pd.DataFrame(progression).to_string(index=False))

joblib.dump(best_model, MODEL_PATH)
print("Modelo guardado exitosamente en model.pkl")
