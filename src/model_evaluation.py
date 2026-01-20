import numpy as np
import pandas as pd
import pickle
import json
import os
import logging
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

# --- Logging Configuration ---
logger = logging.getLogger('model_evaluation')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

# --- Functions ---

def load_model(model_path):
    try:
        logger.info(f"Loading model from: {model_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
            
        with open(model_path, 'rb') as f:
            clf = pickle.load(f)
            
        logger.info("Model loaded successfully.")
        return clf
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise

def load_test_data(test_data_path):
    try:
        logger.info(f"Loading test data from: {test_data_path}")
        if not os.path.exists(test_data_path):
            raise FileNotFoundError(f"Test data file not found at {test_data_path}")

        test_data = pd.read_csv(test_data_path)
        logger.info(f"Test data loaded. Shape: {test_data.shape}")
        return test_data
    except Exception as e:
        logger.error(f"Error loading test data: {e}")
        raise

def evaluate_model(clf, test_data):
    try:
        logger.info("Starting model evaluation.")
        
        # Splitting features and target
        # Assuming last column is target
        X_test = test_data.iloc[:, :-1].values
        y_test = test_data.iloc[:, -1].values
        
        logger.debug("Performing predictions on test data.")
        y_pred = clf.predict(X_test)
        
        # Check if model supports predict_proba (GradientBoosting does)
        if hasattr(clf, "predict_proba"):
            y_pred_proba = clf.predict_proba(X_test)[:, 1]
        else:
            logger.warning("Model does not support predict_proba. AUC will be calculated on predictions (less accurate).")
            y_pred_proba = y_pred

        logger.debug("Calculating metrics.")
        metrics_dict = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0), # zero_division=0 prevents warnings
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        logger.info(f"Evaluation complete. Metrics: {metrics_dict}")
        return metrics_dict
    except ValueError as e:
        logger.error(f"Value error during evaluation (check data shapes): {e}")
        raise
    except Exception as e:
        logger.error(f"Error during model evaluation: {e}")
        raise

def save_metrics(metrics_dict, file_path):
    try:
        logger.info(f"Saving metrics to: {file_path}")
        with open(file_path, 'w') as file:
            json.dump(metrics_dict, file, indent=4)
        logger.info("Metrics saved successfully.")
    except OSError as e:
        logger.error(f"OS error while saving metrics: {e}")
        raise
    except Exception as e:
        logger.error(f"Error saving metrics JSON: {e}")
        raise

def main():
    try:
        logger.info("Evaluation execution started.")
        
        # Define paths
        model_path = 'model.pkl'
        test_data_path = os.path.join('data', 'features', 'test_bow.csv')
        metrics_path = 'metrics.json'
        
        # Execute pipeline
        clf = load_model(model_path)
        test_data = load_test_data(test_data_path)
        metrics = evaluate_model(clf, test_data)
        save_metrics(metrics, metrics_path)
        
        logger.info("Evaluation execution finished successfully.")
        
    except Exception as e:
        logger.critical(f"Evaluation pipeline failed: {e}")
        # raise

if __name__ == "__main__":
    main()