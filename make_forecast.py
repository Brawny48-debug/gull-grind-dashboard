"""Fit the models and save forecast_2026.csv."""

import pandas as pd

from forecast_model import fit_models, forecast_calendar, typical_weather

sales = pd.read_csv("data/gull_grind_daily_sales.csv", parse_dates=["date"])
daily_high = sales.drop_duplicates("date").set_index("date")["temp_high_c"].interpolate()
sales["temp_high_c"] = sales["date"].map(daily_high)
calendar = pd.read_csv("data/gull_grind_calendar_2026.csv", parse_dates=["date"])

models = fit_models(sales)
for store, model in models.items():
    print(store, "R-squared:", round(model.rsquared, 3))

calendar["forecast_total_sales"] = forecast_calendar(models, calendar, typical_weather(sales))
output = calendar[["date", "store_id", "forecast_total_sales"]]
output.to_csv("forecast_2026.csv", index=False, float_format="%.2f")

print("Rows saved:", len(output))
print("Missing values:", output["forecast_total_sales"].isna().sum())
print("Total 2026 sales:", round(output["forecast_total_sales"].sum()))