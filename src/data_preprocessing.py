import numpy as np
import pandas as pd
import os
import re
import nltk
import string
import logging
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, SnowballStemmer

# --- Logging Configuration ---
logger = logging.getLogger('data_preprocessing')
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

# --- NLTK Resource Handling ---
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    logger.info("NLTK resources checked/downloaded successfully.")
except Exception as e:
    logger.error(f"Failed to download NLTK resources: {e}")
    raise

# --- Functions ---

def read_data(train_csv_path, test_csv_path):
    try:
        logger.info("Attempting to read raw data.")
        curr_path = os.path.join('data', 'raw')
        
        train_full_path = os.path.join(curr_path, train_csv_path)
        test_full_path = os.path.join(curr_path, test_csv_path)
        
        logger.debug(f"Reading train file from: {train_full_path}")
        train_data = pd.read_csv(train_full_path)
        
        logger.debug(f"Reading test file from: {test_full_path}")
        test_data = pd.read_csv(test_full_path)
        
        logger.info(f"Data loaded successfully. Train shape: {train_data.shape}, Test shape: {test_data.shape}")
        return train_data, test_data
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        raise
    except pd.errors.EmptyDataError:
        logger.error("One of the input CSV files is empty.")
        raise
    except Exception as e:
        logger.error(f"Unexpected error reading data: {e}")
        raise

def lemmitization(text):
    try:
        if not isinstance(text, str):
            return text
        lemmatizer = WordNetLemmatizer()
        text = text.split()
        text = [lemmatizer.lemmatize(y) for y in text]
        return " ".join(text)
    except Exception as e:
        logger.error(f"Error in lemmatization: {e}")
        return text # Return original on error to allow pipeline to continue

def remove_stop_words(text):
    try:
        if not isinstance(text, str):
            return text
        stop_words = set(stopwords.words('english'))
        text = [i for i in str(text).split() if i not in stop_words]
        return " ".join(text)
    except Exception as e:
        logger.error(f"Error removing stop words: {e}")
        return text

def removing_numbers(text):
    try:
        if not isinstance(text, str):
            return text
        return ' '.join([i for i in text.split() if not i.isdigit()])
    except Exception as e:
        logger.error(f"Error removing numbers: {e}")
        return text

def removing_punctuations(text):
    try:
        if not isinstance(text, str):
            return text
        # removing punc.
        # Note: Kept your specific regex for Arabic comma (،) and question mark (؟)
        text = re.sub('[%s]' % re.escape("""!"#$%&'()*+,،-./:;<=>؟?@[\]^_`{|}~"""), ' ', text)
        text = text.replace('؛', "")

        # removing extra white space
        text = re.sub('\s+', ' ', text)
        text = ' '.join(text.split())
        return text.strip()
    except Exception as e:
        logger.error(f"Error removing punctuations: {e}")
        return text

def lower_case(text):
    try:
        if not isinstance(text, str):
            return text
        text = text.split()
        text = [i.lower() for i in text]
        return ' '.join(text)
    except Exception as e:
        logger.error(f"Error converting to lower case: {e}")
        return text

def removing_urls(text):
    try:
        if not isinstance(text, str):
            return text
        url_pattern = re.compile(r'https?://\S+|www\.\S+')
        return url_pattern.sub(r'', text)
    except Exception as e:
        logger.error(f"Error removing URLs: {e}")
        return text

def normalize_text(df):
    try:
        logger.info("Starting text normalization.")
        
        if 'content' not in df.columns:
            raise KeyError("Column 'content' not found in DataFrame.")

        # Applied step-by-step with logging to track progress
        logger.debug("Applying: Lower case")
        df.content = df.content.apply(lambda content : lower_case(content))
        
        logger.debug("Applying: Stop words removal")
        df.content = df.content.apply(lambda content : remove_stop_words(content))
        
        logger.debug("Applying: Number removal")
        df.content = df.content.apply(lambda content : removing_numbers(content))
        
        logger.debug("Applying: Punctuation removal")
        df.content = df.content.apply(lambda content : removing_punctuations(content))
        
        logger.debug("Applying: URL removal")
        df.content = df.content.apply(lambda content : removing_urls(content))
        
        logger.debug("Applying: Lemmatization")
        df.content = df.content.apply(lambda content : lemmitization(content))
        
        logger.info("Text normalization completed.")
        return df
    except KeyError as e:
        logger.error(f"Missing column error: {e}")
        raise
    except Exception as e:
        logger.error(f"Error during text normalization: {e}")
        raise

def save_data(train_processed_data, test_processed_data, folder_name):
    try:
        data_path = os.path.join('data', folder_name)
        logger.info(f"Saving processed data to: {data_path}")
        
        os.makedirs(data_path, exist_ok=True)

        train_save_path = os.path.join(data_path, 'train_processed.csv')
        test_save_path = os.path.join(data_path, 'test_processed.csv')

        train_processed_data.to_csv(train_save_path, index=False)
        test_processed_data.to_csv(test_save_path, index=False)
        
        logger.info(f"Processed data saved successfully at {data_path}")
    except OSError as e:
        logger.error(f"OS error while saving files: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error saving data: {e}")
        raise

def main():
    try:
        logger.info("Preprocessing execution started.")
        
        train_data, test_data = read_data('train.csv', 'test.csv')
        
        train_processed_data = normalize_text(train_data)
        test_processed_data = normalize_text(test_data)

        save_data(train_processed_data, test_processed_data, folder_name='processed')
        
        logger.info("Preprocessing execution finished successfully.")
        
    except Exception as e:
        logger.critical(f"Preprocessing failed: {e}")
        # raise # Uncomment if you want to see the stack trace in the terminal

if __name__ == "__main__":
    main()

        # Applied step
# import numpy as np
# import pandas as pd

# import os

# import re
# import nltk
# import string

# import nltk
# from nltk.corpus import stopwords
# from nltk.stem import WordNetLemmatizer, SnowballStemmer

# nltk.download('stopwords')
# nltk.download('wordnet')

# def read_data(train_csv_path, test_csv_path):
#     curr_path = './data/raw/'
#     tr , te = curr_path + train_csv_path , curr_path + test_csv_path
#     train_data = pd.read_csv(tr)
#     test_data =  pd.read_csv(te)
#     return train_data, test_data

# def lemmitization(text):
#     lemmatizer = WordNetLemmatizer()
#     text = text.split()
#     text = [lemmatizer.lemmatize(y) for y in text]
#     return " ".join(text)

# def remove_stop_words(text):
#     stop_words = set(stopwords.words('english'))
#     text = [i for i in str(text).split() if i not in stop_words]
#     return " ".join(text)

# def removing_numbers(text):
#     return ' '.join([i for i in text.split() if not i.isdigit()])

# def removing_punctuations(text):

#     # removing punc.
#     text = re.sub('[%s]' % re.escape("""!"#$%&'()*+,،-./:;<=>؟?@[\]^_`{|}~"""), ' ', text)
#     text = text.replace('؛',"", )

#     # removing extra white space
#     text = re.sub('\s+', ' ', text)
#     text = ' '.join(text.split())
#     return text.strip()

# def lower_case(text):
#     text = text.split()
#     text = [i.lower() for i in text]
#     return ' '.join(text)

# def removing_urls(text):
#     url_pattern = re.compile(r'https?://\S+|www\.\S+')
#     return url_pattern.sub(r'', text)

# def normalize_text(df):
#     df.content = df.content.apply(lambda content : lower_case(content))
#     df.content = df.content.apply(lambda content : remove_stop_words(content))
#     df.content = df.content.apply(lambda content : removing_numbers(content))
#     df.content = df.content.apply(lambda content : removing_punctuations(content))
#     df.content = df.content.apply(lambda content : removing_urls(content))
#     df.content = df.content.apply(lambda content : lemmitization(content))
#     return df

# def save_data(train_processed_data, test_processed_data,folder_name):

#     data_path = os.path.join('data',folder_name)
#     os.makedirs(data_path)

#     train_processed_data.to_csv(os.path.join(data_path,'train_processed.csv'))
#     test_processed_data.to_csv(os.path.join(data_path,'test_processed.csv'))



# def main():

#     train_data , test_data = read_data('train.csv','test.csv')
#     train_processed_data = normalize_text(train_data)
#     test_processed_data = normalize_text(test_data)

#     save_data(train_processed_data,test_processed_data,folder_name='processed')


# if __name__ == "__main__":
#     main()