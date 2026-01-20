import numpy as np
import pandas as pd
import os
from sklearn.feature_extraction.text import CountVectorizer
import yaml
import logging

# --- Logging Configuration ---
logger = logging.getLogger('feature_engineering')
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

def load_params(stage, param_name):
    try:
        logger.info(f"Loading parameter '{param_name}' for stage '{stage}'.")
        with open('params.yaml', 'r') as f:
            params = yaml.safe_load(f)
        
        param_val = params[stage][param_name]
        logger.debug(f"Parameter loaded: {param_val}")
        return param_val
    except FileNotFoundError:
        logger.error("params.yaml file not found.")
        raise
    except KeyError as e:
        logger.error(f"Parameter or stage not found in params.yaml: {e}")
        raise
    except Exception as e:
        logger.error(f"Error loading parameters: {e}")
        raise

def read_data(train_csv_path, test_csv_path):
    try:
        logger.info("Reading processed data.")
        curr_path = os.path.join('data', 'processed')
        
        # Safe path joining
        tr = os.path.join(curr_path, train_csv_path)
        te = os.path.join(curr_path, test_csv_path)
        
        logger.debug(f"Reading train file: {tr}")
        train_data = pd.read_csv(tr)
        
        logger.debug(f"Reading test file: {te}")
        test_data = pd.read_csv(te)
        
        logger.info(f"Data read successfully. Train shape: {train_data.shape}, Test shape: {test_data.shape}")
        return train_data, test_data
    except FileNotFoundError as e:
        logger.error(f"Processed data file not found: {e}")
        raise
    except Exception as e:
        logger.error(f"Error reading data: {e}")
        raise

def handle_missing_data(train_data, test_data):
    try:
        logger.info("Handling missing data.")
        
        # Verify required columns exist
        if 'content' not in train_data.columns or 'sentiment' not in train_data.columns:
            raise KeyError("Missing 'content' or 'sentiment' columns in training data.")
        
        train_data.fillna('', inplace=True)
        test_data.fillna('', inplace=True)

        X_train = train_data['content'].values
        y_train = train_data['sentiment'].values

        X_test = test_data['content'].values
        y_test = test_data['sentiment'].values
        
        logger.debug("Missing data handled and features separated.")
        return X_train, X_test, y_train, y_test
    except Exception as e:
        logger.error(f"Error handling missing data: {e}")
        raise

def make_feature(X_train, X_test, y_train, y_test):
    try:
        logger.info("Starting feature extraction (Bag of Words).")
        
        max_features = load_params('feature_engineering', 'max_features')
        logger.debug(f"Using max_features={max_features}")
        
        vectorizer = CountVectorizer(max_features=max_features)

        logger.debug("Fitting vectorizer on train data.")
        X_train_bow = vectorizer.fit_transform(X_train)
        
        logger.debug("Transforming test data.")
        X_test_bow = vectorizer.transform(X_test)

        # Convert to Dense DataFrame (Warning: High memory usage for large datasets)
        logger.debug("Converting sparse matrix to DataFrame.")
        train_df = pd.DataFrame(X_train_bow.toarray())
        train_df['label'] = y_train

        test_df = pd.DataFrame(X_test_bow.toarray())
        test_df['label'] = y_test
        
        logger.info(f"Feature extraction complete. Feature shape: {train_df.shape}")
        return train_df, test_df
    except MemoryError:
        logger.error("Memory Error: The dataset is too large to convert to a dense array. Try reducing 'max_features'.")
        raise
    except Exception as e:
        logger.error(f"Error during feature extraction: {e}")
        raise

def save_data(train_df, test_df, folder_name):
    try:
        data_path = os.path.join('data', folder_name)
        logger.info(f"Saving features to: {data_path}")
        
        os.makedirs(data_path, exist_ok=True)

        train_save_path = os.path.join(data_path, 'train_bow.csv')
        test_save_path = os.path.join(data_path, 'test_bow.csv')

        train_df.to_csv(train_save_path, index=False)
        test_df.to_csv(test_save_path, index=False)
        
        logger.info("Features saved successfully.")
    except OSError as e:
        logger.error(f"OS error while saving files: {e}")
        raise
    except Exception as e:
        logger.error(f"Error saving features: {e}")
        raise

def main():
    try:
        logger.info("Feature engineering execution started.")
        
        train_data, test_data = read_data('train_processed.csv', 'test_processed.csv')
        X_train, X_test, y_train, y_test = handle_missing_data(train_data, test_data)
        train_df, test_df = make_feature(X_train, X_test, y_train, y_test)
        save_data(train_df, test_df, folder_name='features')
        
        logger.info("Feature engineering execution finished successfully.")
        
    except Exception as e:
        logger.critical(f"Feature engineering failed: {e}")
        # raise # Uncomment to crash the script on failure

if __name__ == "__main__":
    main()
