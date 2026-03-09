# Production-Ready House Price Prediction using Apache Spark MLlib

This project demonstrates a professional implementation of a machine learning workflow using **PySpark MLlib**. It predicts house prices based on various structural features and includes data generation, model training, evaluation, logging, and model persistence.

## Project Structure
- `house_price_prediction.py`: The main script that runs the entire ML pipeline (loading data, preprocessing, training, evaluation, and saving).
- `generate_data.py`: A helper script designed to create a synthetic dataset of house prices (`house_prices_large.csv`).
- `requirements.txt`: Python package dependencies.
- `saved_models/`: Directory where the trained Spark ML models are exported.

## Getting Started

### Prerequisites
- Python 3.8+
- Apache Spark (PySpark)
- Java 8 or later (Required by Spark)

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/zaidmoen/spark_houseprice.git
   cd spark_houseprice
   ```
2. Install the necessary Python packages:
   ```bash
   pip install -r requirements.txt
   ```

### Execution Steps
1. **Generate Data (Optional but Recommended)**:
   Create a larger, randomized dataset (1000 records) to train the model effectively.
   ```bash
   python generate_data.py
   ```
   This will create `house_prices_large.csv`.

2. **Train the Model**:
   Run the main script to execute the PySpark ML pipeline.
   ```bash
   python house_price_prediction.py
   ```
   
   *You should see output logs indicating the progress: Session Creation -> Data Loading -> Preprocessing -> Training -> Evaluation -> Saving.*

## Key Features & Techniques Used
- **Modular Design**: The pipeline is broken down into independent, testable functions (`load_data`, `preprocess_data`, etc.).
- **Logging**: Replaced standard prints with standard Python `logging` to track execution states.
- **Spark ML Vectors**: Proper utilization of `VectorAssembler` to pack features into vector format required by Spark MLlib estimators.
- **Model Persistence**: The `LinearRegressionModel` is saved to disk (`saved_models/`) enabling future loading and inference without retraining.
- **Metrics**: Validation via `RegressionEvaluator` to compute Root Mean Squared Error (RMSE) and R-Squared (R2) score.
