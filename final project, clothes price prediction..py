# Databricks notebook source


# COMMAND ----------


spark.sql("CREATE SCHEMA IF NOT EXISTS clothes_db")


spark.sql("USE clothes_db")


spark.sql("SELECT current_catalog(), current_schema()").show()


# COMMAND ----------

raw_df = spark.table("main.default.clothes_price_prediction_data")  


# COMMAND ----------

spark.sql("CREATE SCHEMA IF NOT EXISTS clothes_db")
spark.sql("USE SCHEMA clothes_db")


# COMMAND ----------

raw_df.write.mode("overwrite").format("delta").saveAsTable("clothes_price_raw")

spark.sql("SHOW TABLES IN clothes_db").show()


# COMMAND ----------

from pyspark.sql import functions as F

spark.sql("USE SCHEMA clothes_db")

raw_df = spark.table("clothes_price_raw")


df = raw_df

df = df.filter(F.col("Price").isNotNull() & (F.col("Price") > 0))
df = df.withColumn("Price", F.col("Price").cast("double"))

string_cols = ["Brand", "Category", "Color", "Size", "Material"]
for c in string_cols:
    df = df.withColumn(c, F.trim(F.col(c)))

df = (
    df.withColumn("Brand", F.initcap("Brand"))
      .withColumn("Category", F.initcap("Category"))
      .withColumn("Color", F.initcap("Color"))
      .withColumn("Material", F.initcap("Material"))
      .withColumn("Size", F.upper("Size"))
)

df = df.fillna({
    "Brand": "Unknown",
    "Category": "Unknown",
    "Color": "Unknown",
    "Size": "Unknown",
    "Material": "Unknown"
})

df = df.dropDuplicates()

df.show(10, truncate=False)
print("Clean row count:", df.count())


# COMMAND ----------

df.write.mode("overwrite").format("delta").saveAsTable("clothes_price_clean")

spark.sql("SHOW TABLES IN clothes_db").show()


# COMMAND ----------

# MAGIC %sql
# MAGIC USE SCHEMA clothes_db;
# MAGIC
# MAGIC SELECT
# MAGIC   Brand,
# MAGIC   COUNT(*)                          AS num_items,
# MAGIC   ROUND(AVG(Price), 2)              AS avg_price,
# MAGIC   MIN(Price)                        AS min_price,
# MAGIC   MAX(Price)                        AS max_price
# MAGIC FROM clothes_price_clean
# MAGIC GROUP BY Brand
# MAGIC ORDER BY avg_price DESC;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC USE SCHEMA clothes_db;
# MAGIC
# MAGIC SELECT
# MAGIC   Category,
# MAGIC   Material,
# MAGIC   COUNT(*)                         AS num_items,
# MAGIC   ROUND(AVG(Price), 2)             AS avg_price
# MAGIC FROM clothes_price_clean
# MAGIC GROUP BY Category, Material
# MAGIC HAVING COUNT(*) >= 5             
# MAGIC ORDER BY avg_price DESC;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC USE SCHEMA clothes_db;
# MAGIC
# MAGIC SELECT
# MAGIC   Brand,
# MAGIC   ROUND(AVG(Price), 2) AS avg_price,
# MAGIC   RANK() OVER (ORDER BY AVG(Price) DESC) AS price_rank
# MAGIC FROM clothes_price_clean
# MAGIC GROUP BY Brand
# MAGIC ORDER BY price_rank;
# MAGIC

# COMMAND ----------

from pyspark.sql import functions as F

spark.sql("USE SCHEMA clothes_db")

df = spark.table("clothes_price_clean")

df.printSchema()
df.show(5, truncate=False)


# COMMAND ----------


df.select("Price").describe().show()


quantiles = df.approxQuantile("Price", [0.25, 0.5, 0.75], 0.01)
print("25th, 50th, 75th percentiles:", quantiles)


# COMMAND ----------

df.groupBy("Category").agg(
    F.count("*").alias("num_items"),
    F.round(F.avg("Price"), 2).alias("avg_price")
).orderBy(F.col("avg_price").desc()).show()


# COMMAND ----------

df.groupBy("Size").agg(
    F.count("*").alias("num_items"),
    F.round(F.avg("Price"), 2).alias("avg_price")
).orderBy("Size").show()


# COMMAND ----------

df.groupBy("Color").agg(
    F.count("*").alias("num_items"),
    F.round(F.avg("Price"), 2).alias("avg_price")
).orderBy(F.col("num_items").desc()).show(10)


# COMMAND ----------

from pyspark.sql import functions as F


spark.sql("USE CATALOG workspace")      
spark.sql("USE SCHEMA clothes_db")

df = spark.table("clothes_price_clean")

df.printSchema()
df.show(5, truncate=False)


# COMMAND ----------

from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml import Pipeline


cat_cols = ["Brand", "Category", "Color", "Size", "Material"]


indexers = [
    StringIndexer(
        inputCol=c,
        outputCol=f"{c}_idx",
        handleInvalid="keep"       
    )
    for c in cat_cols
]


encoder = OneHotEncoder(
    inputCols=[f"{c}_idx" for c in cat_cols],
    outputCols=[f"{c}_ohe" for c in cat_cols]
)


assembler = VectorAssembler(
    inputCols=[f"{c}_ohe" for c in cat_cols],
    outputCol="features"
)


lr = LinearRegression(
    featuresCol="features",
    labelCol="Price"
)


pipeline = Pipeline(stages=indexers + [encoder, assembler, lr])


# COMMAND ----------


train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)


model = pipeline.fit(train_df)


predictions = model.transform(test_df)

predictions.select(
    "Brand", "Category", "Color", "Size", "Material", "Price", "prediction"
).show(20, truncate=False)


# COMMAND ----------

from pyspark.ml.evaluation import RegressionEvaluator

evaluator_rmse = RegressionEvaluator(
    labelCol="Price",
    predictionCol="prediction",
    metricName="rmse"
)

evaluator_r2 = RegressionEvaluator(
    labelCol="Price",
    predictionCol="prediction",
    metricName="r2"
)

rmse = evaluator_rmse.evaluate(predictions)
r2 = evaluator_r2.evaluate(predictions)

print(f"RMSE: {rmse:.2f}")
print(f"R²:   {r2:.3f}")


# COMMAND ----------

predictions.select(
    "Brand", "Category", "Color", "Size", "Material", "Price", "prediction"
).write.mode("overwrite").format("delta").saveAsTable("clothes_price_predictions")



# COMMAND ----------

spark.sql("SHOW TABLES IN clothes_db").show()
