import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import GradientBoostingClassifier
import yaml
import logging

# --- Logging Configuration ---
logger = logging.getLogger('model_building')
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

def read_data(train_csv_path):
    try:
        logger.info(f"Reading training data from: {train_csv_path}")
        curr_path = os.path.join('data', 'features')
        train_full_path = os.path.join(curr_path, train_csv_path)
        
        if not os.path.exists(train_full_path):
            raise FileNotFoundError(f"File not found at {train_full_path}")

        train_data = pd.read_csv(train_full_path)
        logger.info(f"Data loaded successfully. Shape: {train_data.shape}")
        return train_data
    except Exception as e:
        logger.error(f"Error reading training data: {e}")
        raise

def train_model(train_data):
    try:
        logger.info("Starting model training.")
        
        # Splitting features and target
        # Assuming the last column is the target 'label'
        X_train = train_data.iloc[:, 0:-1].values
        y_train = train_data.iloc[:, -1].values
        
        logger.debug(f"Features shape: {X_train.shape}, Target shape: {y_train.shape}")
        
        n_estimators = load_params('model_building', 'n_estimators')
        learning_rate = load_params('model_building', 'learning_rate')
        
        logger.info(f"Initializing GradientBoostingClassifier with n_estimators={n_estimators}, learning_rate={learning_rate}")
        
        clf = GradientBoostingClassifier(n_estimators=n_estimators, learning_rate=learning_rate)
        clf.fit(X_train, y_train)
        
        logger.info("Model trained successfully.")
        return clf
    except ValueError as e:
        logger.error(f"Value error during training (check data for NaNs or Infinity): {e}")
        raise
    except Exception as e:
        logger.error(f"Error during model training: {e}")
        raise

def save_model(clf):
    try:
        logger.info("Saving trained model to 'model.pkl'.")
        with open('model.pkl', 'wb') as f:
            pickle.dump(clf, f)
        logger.info("Model saved successfully.")
    except OSError as e:
        logger.error(f"OS error while saving model: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error saving model: {e}")
        raise

def main():
    try:
        logger.info("Model building execution started.")
        
        train_data = read_data('train_bow.csv')
        clf = train_model(train_data)
        save_model(clf)
        
        logger.info("Model building execution finished successfully.")
        
    except Exception as e:
        logger.critical(f"Model building failed: {e}")
        # raise # Uncomment to crash script on failure

if __name__ == "__main__":
    main()
# import numpy as np
# import pandas as pd
# import pickle
# from sklearn.ensemble import GradientBoostingClassifier
# import yaml

# def read_data(train_csv_path, test_csv_path=None):
#     curr_path = './data/features/'
#     tr = curr_path + train_csv_path
#     train_data = pd.read_csv(tr)
#     #test_data =  pd.read_csv(te)
#     return train_data

# def load_params(stage,param_name):
#     param_val = yaml.safe_load(open('params.yaml','r'))[stage][param_name]
#     return param_val

# def train_model(train_data):
#     X_train = train_data.iloc[:,0:-1].values
#     y_train = train_data.iloc[:,-1].values
    
#     n_estimators = load_params('model_building','n_estimators')
#     learning_rate = load_params('model_building','learning_rate')

#     clf = GradientBoostingClassifier(n_estimators=n_estimators, learning_rate=learning_rate)
#     clf.fit(X_train,y_train)
#     return clf

# def save_model(clf):
#     pickle.dump(clf,open('model.pkl','wb'))

# def main():

#     train_data = read_data('train_bow.csv')
#     clf = train_model(train_data)
#     save_model(clf)

# if __name__ == "__main__":
#     main()