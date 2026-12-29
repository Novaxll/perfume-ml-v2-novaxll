import warnings
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

warnings.filterwarnings('ignore')
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / 'data' / 'Perfumes_dataset.csv'
df = pd.read_csv(DATA_PATH)
df = df[df['brand'] != 'Brand'].dropna(axis=0)

longevity_map = {'Light': 3, 'Medium': 6, 'Strong': 9, 'Very Strong': 12}
df['y'] = df['longevity'].map(longevity_map).fillna(6)

X = df[['brand', 'type', 'category', 'target_audience']]
y = df['y']
mean_y = y.mean()

X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=0)
prep = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['brand', 'type', 'category', 'target_audience'])])

dt = Pipeline([('prep', prep), ('model', DecisionTreeRegressor(max_leaf_nodes=150, random_state=1))])
dt.fit(X_tr, y_tr)
mae_dt = mean_absolute_error(y_va, dt.predict(X_va))

rf = Pipeline([('prep', prep), ('model', RandomForestRegressor(n_estimators=100, random_state=1))])
rf.fit(X_tr, y_tr)
mae_rf = mean_absolute_error(y_va, rf.predict(X_va))

xgb = Pipeline([('prep', prep), ('model', XGBRegressor(n_estimators=100, learning_rate=0.05, random_state=1))])
xgb.fit(X_tr, y_tr)
mae_xgb = mean_absolute_error(y_va, xgb.predict(X_va))

res = pd.DataFrame({
    'Model': ['DecisionTree_Tuned', 'RandomForest', 'XGBoost'],
    'MAE_Hours': [round(mae_dt, 4), round(mae_rf, 4), round(mae_xgb, 4)],
    'Error_Pct': [f"{(mae_dt/mean_y)*100:.2f}%", f"{(mae_rf/mean_y)*100:.2f}%", f"{(mae_xgb/mean_y)*100:.2f}%"]
})
print(res.to_string(index=False))
