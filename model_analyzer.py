import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
import scipy.stats as stats

def train_xgboost(train_df, test_df):
    X_train = train_df.drop(columns=["nba_pra", "year"])
    y_train = train_df["nba_pra"]
    X_test = test_df.drop(columns=["nba_pra", "year"])
    y_test = test_df["nba_pra"]

    xg_reg = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    )
    xg_reg.fit(X_train, y_train)
    y_pred = xg_reg.predict(X_test)
    return mean_absolute_error(y_test, y_pred), r2_score(y_test, y_pred)

def train_ridge(train_df, test_df):
    X_train = train_df.drop(columns=["nba_pra", "year"])
    y_train = train_df["nba_pra"]
    X_test = test_df.drop(columns=["nba_pra", "year"])
    y_test = test_df["nba_pra"]

    ridge = Ridge(alpha=10.0, random_state=42)
    ridge.fit(X_train, y_train)
    y_pred = ridge.predict(X_test)
    return mean_absolute_error(y_test, y_pred), r2_score(y_test, y_pred)

def perform_anova(filtered_df):
    groups = [
        group["nba_pra"].values
        for name, group in filtered_df.groupby("college_conference")
    ]
    return stats.f_oneway(*groups)
