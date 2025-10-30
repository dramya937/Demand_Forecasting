from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.feature import VectorAssembler
from pyspark.ml import Pipeline
from preprocess import load_data, preprocess_data

sales_df, products_df, inventory_df = load_data()
df = preprocess_data(sales_df, products_df, inventory_df)

assembler = VectorAssembler(inputCols=["price", "inventory_level"], outputCol="features")
rf = RandomForestRegressor(featuresCol="features", labelCol="sales_quantity")

pipeline = Pipeline(stages=[assembler, rf])
model = pipeline.fit(df)

model.write().overwrite().save("outputs/rf_demand_model")
