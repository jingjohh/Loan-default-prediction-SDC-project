# Shared Spark session helper for notebooks and scripts.

from pyspark.sql import SparkSession


def get_spark(app_name: str, shuffle_partitions: int = 8) -> SparkSession:
    # Local session. The dataset is small, so use fewer shuffle partitions than the default 200.
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark
