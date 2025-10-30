from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession
from preprocess import load_data, preprocess_data

spark = SparkSession.builder.appName("EvaluateDemandModel").getOrCreate()
model = PipelineModel.load("outputs/rf_demand_model")

sales_df, products_df, inventory_df = load_data()
df = preprocess_data(sales_df, products_df, inventory_df)

predictions = model.transform(df)
evaluator = RegressionEvaluator(labelCol="sales_quantity", predictionCol="prediction", metricName="rmse")
rmse = evaluator.evaluate(predictions)
print(f"RMSE: {rmse}")
