from pyspark.ml import PipelineModel
from preprocess import load_data, preprocess_data

model = PipelineModel.load("outputs/rf_demand_model")

sales_df, products_df, inventory_df = load_data()
future_df = preprocess_data(sales_df, products_df, inventory_df)

predictions = model.transform(future_df)
predictions.select("date", "product_id", "prediction").toPandas().to_csv("outputs/forecasts.csv", index=False)
