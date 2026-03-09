import logging
import os
from typing import Tuple
from pyspark.sql import SparkSession, DataFrame
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression, LinearRegressionModel
from pyspark.ml.evaluation import RegressionEvaluator

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
CONFIG = {
    "app_name": "House Price Prediction Professional",
    "data_path": "house_prices_large.csv", # Updated to use the generated dataset
    "model_save_path": "saved_models/lr_house_price_model",
    "features": ['sqft', 'bedrooms', 'bathrooms', 'age'],
    "target": "price",
    "train_split": 0.8,
    "test_split": 0.2,
    "random_seed": 42
}

def create_spark_session(app_name: str) -> SparkSession:
    """Initializes and returns a SparkSession."""
    logger.info(f"Initializing SparkSession with name: {app_name}")
    spark = SparkSession.builder \
        .appName(app_name) \
        .getOrCreate()
    return spark

def load_data(spark: SparkSession, file_path: str) -> DataFrame:
    """Loads dataset from CSV file."""
    logger.info(f"Loading data from {file_path}")
    df = spark.read.csv(file_path, header=True, inferSchema=True)
    logger.info(f"Dataset loaded successfully with {df.count()} records.")
    return df

def preprocess_data(df: DataFrame, feature_cols: list) -> DataFrame:
    """Assembles feature columns into a vector for Spark ML."""
    logger.info(f"Assembling features: {feature_cols}")
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    return assembler.transform(df)

def train_model(train_data: DataFrame, features_col: str, label_col: str) -> LinearRegressionModel:
    """Trains a Linear Regression model."""
    logger.info("Training Linear Regression model...")
    lr = LinearRegression(featuresCol=features_col, labelCol=label_col)
    model = lr.fit(train_data)
    logger.info(f"Model trained successfully. Intercept: {model.intercept:.2f}")
    return model

def evaluate_model(predictions: DataFrame, label_col: str):
    """Evaluates the model using RMSE and R2."""
    logger.info("Evaluating model performance...")
    
    evaluator_rmse = RegressionEvaluator(labelCol=label_col, predictionCol="prediction", metricName="rmse")
    rmse = evaluator_rmse.evaluate(predictions)
    
    evaluator_r2 = RegressionEvaluator(labelCol=label_col, predictionCol="prediction", metricName="r2")
    r2 = evaluator_r2.evaluate(predictions)

    logger.info(f"Metrics -> RMSE: {rmse:.2f} | R2 Score: {r2:.4f}")

def save_model(model: LinearRegressionModel, path: str):
    """Saves the trained model to disk."""
    logger.info(f"Saving model to {path}...")
    # Overwrite if exists
    model.write().overwrite().save(path)
    logger.info("Model saved successfully.")

def main():
    spark = None
    try:
        spark = create_spark_session(CONFIG["app_name"])
        
        # 1. Load Data
        df = load_data(spark, CONFIG["data_path"])
        
        # 2. Preprocess Data
        data = preprocess_data(df, CONFIG["features"])
        
        # 3. Split Data
        logger.info(f"Splitting data into {CONFIG['train_split']*100}% train and {CONFIG['test_split']*100}% test")
        train_data, test_data = data.randomSplit([CONFIG["train_split"], CONFIG["test_split"]], seed=CONFIG["random_seed"])
        
        # 4. Train Model
        model = train_model(train_data, "features", CONFIG["target"])
        
        # 5. Make Predictions & Evaluate
        predictions = model.transform(test_data)
        evaluate_model(predictions, CONFIG["target"])
        
        # 6. Save Model
        save_model(model, CONFIG["model_save_path"])

    except Exception as e:
        logger.error(f"An error occurred during execution: {e}", exc_info=True)
    finally:
        if spark:
            logger.info("Stopping SparkSession.")
            spark.stop()

if __name__ == "__main__":
    main()
