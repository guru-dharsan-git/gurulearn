# Forecasting — `Forecaster`

```python
fc = gl.Forecaster(horizon=14, lags=None, models=None, season_length=None)
fc.fit(df, target="sales", date="date", id_column="store", freq=None)
fc.predict()                 # date, forecast, lower_80, upper_80, lower_95, upper_95
fc.predict(horizon=30, series="store_1")
fc.evaluate()                # back-test MAE / RMSE / MAPE;  fc.evaluate(new_actuals_df)
fc.plot(series="store_1")
```

Models compared on a back-test of the last `horizon` points: ridge, random forest, gradient boosting (all on lag + calendar features), seasonal naive and naive. Pass `models=` to restrict or to add your own regressor.
