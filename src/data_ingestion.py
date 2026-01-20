import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
import yaml
import logging

# --- Logging Configuration ---
logger = logging.getLogger('data_ingestion')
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

def read_data(url):
    try:
        logger.info(f"Attempting to read data from URL: {url}")
        df = pd.read_csv(url)
        logger.info(f"Data read successfully. Shape: {df.shape}")
        return df
    except pd.errors.EmptyDataError:
        logger.error("The data at the URL is empty.")
        raise
    except Exception as e:
        logger.error(f"Failed to read data: {e}")
        raise

def processed_data(df):
    try:
        logger.info("Starting data processing.")
        
        # Check if required columns exist
        if 'tweet_id' not in df.columns or 'sentiment' not in df.columns:
            raise KeyError("Missing required columns 'tweet_id' or 'sentiment'")

        df.drop(columns=['tweet_id'], inplace=True)
        
        final_df = df[df['sentiment'].isin(['happiness', 'sadness'])].copy() # .copy() prevents SettingWithCopyWarning
        final_df['sentiment'].replace({'happiness': 1, 'sadness': 0}, inplace=True)
        
        logger.info("Data processing completed successfully.")
        return final_df
    except KeyError as e:
        logger.error(f"Column missing in DataFrame: {e}")
        raise
    except Exception as e:
        logger.error(f"Error during data processing: {e}")
        raise

def split_data(final_df, test_size):
    try:
        logger.info(f"Splitting data with test_size={test_size}")
        train_data, test_data = train_test_split(final_df, test_size=test_size, random_state=42)
        logger.info(f"Data split successful. Train shape: {train_data.shape}, Test shape: {test_data.shape}")
        return train_data, test_data
    except ValueError as e:
        logger.error(f"Invalid parameters for split: {e}")
        raise
    except Exception as e:
        logger.error(f"Error during data splitting: {e}")
        raise

def load_params(stage, param_name):
    try:
        logger.info(f"Loading parameter '{param_name}' for stage '{stage}' from params.yaml")
        with open('params.yaml', 'r') as f:
            params = yaml.safe_load(f)
        
        param_value = params[stage][param_name]
        logger.debug(f"Parameter value loaded: {param_value}")
        return param_value
    except FileNotFoundError:
        logger.error("params.yaml file not found.")
        raise
    except KeyError as e:
        logger.error(f"Key not found in params.yaml: {e}")
        raise
    except yaml.YAMLError as e:
        logger.error(f"Error parsing YAML file: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error loading params: {e}")
        raise

def save_data(train_data, test_data, folder_name):
    try:
        data_path = os.path.join('data', folder_name)
        logger.info(f"Saving data to directory: {data_path}")
        
        os.makedirs(data_path, exist_ok=True) # exist_ok=True prevents crash if folder exists
        
        train_path = os.path.join(data_path, 'train.csv')
        test_path = os.path.join(data_path, 'test.csv')
        
        train_data.to_csv(train_path, index=False)
        test_data.to_csv(test_path, index=False)
        
        logger.info("Train and Test data saved successfully.")
    except OSError as e:
        logger.error(f"OS error while saving files: {e}")
        raise
    except Exception as e:
        logger.error(f"Error saving data: {e}")
        raise

def main():
    try:
        logger.info("Execution started.")
        
        df = read_data('https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/main/tweet_emotions.csv')
        final_df = processed_data(df)
        
        test_size = load_params('data_ingestion', 'test_size')
        
        train_data, test_data = split_data(final_df, test_size)
        save_data(train_data, test_data, folder_name='raw')
        
        logger.info("Execution completed successfully.")
        
    except Exception as e:
        logger.critical("Pipeline failed. Check errors.log for details.")
        # We generally don't raise here if we want the script to exit gracefully, 
        # but you can add 'raise' if you want the program to crash with stacktrace.

if __name__ == "__main__":
    main()
