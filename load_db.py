from pyspark.sql import functions as F
from pyspark.sql import SparkSession
from dotenv import load_dotenv
import os

# Establish spark session

load_dotenv()

spark = (
    SparkSession
    .builder
    .appName("PostgreSQLConnection")
    .config("spark.jars", os.getenv('JAR_PATH'))
    .getOrCreate()
)

# Load order book JSONL files and flatten nested bid/ask arrays for JDBC

# change to append only
# change to append only
# change to append only

# orderbook = (
#     spark
#     .read
#     .json(os.path.join('ob_data/', "*.data"))
#     .withColumn("source_file", F.element_at(F.split(F.input_file_name(), "/"), -1))
#     .select(
#         F.col("ts"),
#         F.col("cts"),
#         F.timestamp_millis(F.col("ts")).alias("event_time"),
#         F.col("topic"),
#         F.col("type"),
#         F.col("data.s").alias("symbol"),
#         F.col("data.u").alias("update_id"),
#         F.col("data.seq").alias("seq"),
#         F.to_json(F.col("data.b")).alias("bids"),
#         F.to_json(F.col("data.a")).alias("asks"),
#         F.to_date(F.split(F.col("source_file"), "_").getItem(0)).alias("trade_date"),
#         F.col("source_file"),
#     )
# )

# # Write new order book table

# (
#     orderbook
#     .write
#     .format("jdbc")
#     .option("url", os.getenv('DB_URL'))
#     .option("driver", os.getenv('DB_DRIVER'))
#     .option("dbtable", os.getenv('ORDERBOOK', 'public.orderbook'))
#     .option("user", os.getenv('USERNAME'))
#     .option("password", os.getenv('PASSWORD'))
#     .option("batchsize", "10000")
#     .mode("overwrite")
#     .save()
# )

# Close Session

spark.stop()
