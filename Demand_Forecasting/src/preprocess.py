from pyspark.sql import SparkSession
from pyspark.sql.functions import col

def load_data():
    spark = SparkSession.builder.appName("DemandForecast").getOrCreate()
    sales_df = spark.read.csv("data/raw_sales.csv", header=True, inferSchema=True)
    products_df = spark.read.csv("data/products.csv", header=True, inferSchema=True)
    inventory_df = spark.read.csv("data/inventory.csv", header=True, inferSchema=True)
    return sales_df, products_df, inventory_df

def preprocess_data(sales_df, products_df, inventory_df):
    df = sales_df.join(products_df, on="product_id", how="left")
    df = df.join(inventory_df, on="product_id", how="left")
    df = df.withColumn("sales_ratio", col("sales_quantity") / col("inventory_level"))
    return df
