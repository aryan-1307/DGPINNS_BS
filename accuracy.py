import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

df = pd.read_csv("results.csv")

price_mape = np.mean(
    np.abs((df["market_price"] - df["pred_price"]) / df["market_price"])
) * 100

iv_mape = np.mean(
    np.abs((df["implied_vol"] - df["pred_iv"]) / df["implied_vol"])
) * 100

price_accuracy = 100 - price_mape
iv_accuracy = 100 - iv_mape

price_r2 = r2_score(df["market_price"], df["pred_price"])
iv_r2 = r2_score(df["implied_vol"], df["pred_iv"])

price_mae = mean_absolute_error(df["market_price"], df["pred_price"])
iv_mae = mean_absolute_error(df["implied_vol"], df["pred_iv"])

price_rmse = np.sqrt(
    mean_squared_error(df["market_price"], df["pred_price"])
)

iv_rmse = np.sqrt(
    mean_squared_error(df["implied_vol"], df["pred_iv"])
)

results = pd.DataFrame({
    "Metric": [
        "Price Accuracy (%)",
        "IV Accuracy (%)",
        "Price R2",
        "IV R2",
        "Price MAE",
        "IV MAE",
        "Price RMSE",
        "IV RMSE"
    ],
    "Value": [
        price_accuracy,
        iv_accuracy,
        price_r2,
        iv_r2,
        price_mae,
        iv_mae,
        price_rmse,
        iv_rmse
    ]
})

results.to_csv("numerical_results.csv", index=False)

print(results)
print("\nSaved to numerical_results.csv")