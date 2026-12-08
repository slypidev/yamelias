import base64
import configparser
import math
from collections import Counter
from io import BytesIO

import spacy
from langdetect import detect, detect_langs
import langid
import emoji # NOT django one, just emoji
import re

import pandas as pd
import numpy as np

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

#from scipy.misc import imread
from cv2 import imread
import re
from wordcloud import WordCloud, ImageColorGenerator, STOPWORDS
import string
import nltk

from utils.templates.report_engine.report_engine import ReportEngine
from utils.plots import plot_to_base64 as utilplots

nltk.download('stopwords', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True) # POS TAGGER
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

from cleantext import clean # THIS IS 'clean-text'. not cleantext
import contractions

import json
import warnings
warnings.filterwarnings('ignore')

from langdetect import LangDetectException, DetectorFactory

####################### Global variables #############
stopwords = nltk.corpus.stopwords.words('english') # default
nlp = spacy.load('en_core_web_sm')


# English filter
DetectorFactory.seed = 42
filter_out_languages = ['fr', 'et', None, 'ar', 'cs', 'de', 'ru', 'id', 'so', 'vi', 'pt', 'tl', 'ca',
 'it', 'cy', 'ro', 'da', 'sl', 'nl', 'sw', 'es', 'af', 'hu', 'lt', 'pl', 'no', 'tr',
 'sv', 'bg', 'hr', 'fi', 'sq', 'zh-cn', 'th', 'ko', 'mk', 'sk', 'uk', 'fa', 'ja', 'ne',
 'ur', 'lv', 'el', 'zh-tw', 'mr', 'hi', 'gu', 'he', 'bn', 'kn', 'ml']
english_pattern = re.compile(r'[A-Za-z0-9\s]+')

preprocess_config_default = {
    'prepare_dataset':True, # Do some operations BEFORE preprocessing on the dataset
    'lowercase' : True,
    'remove_stopwords' : True,
    'filter_english' : True,
    #'keep_emoji' : True,
    'clean_n' : True,
    'clean_t' : True,
    'clean_links' : True,
    'fix_contractions' : True,
    'remove_whitespace' : True,
    'custom_stopwords' : True,
    'separate_hashtags_mentions':True,
    'generate_report' : True,
}

preprocess_config_variables_default = {
    'title_column': 'title_column_here',
    'content_text_column': 'content_text_column_here',
    'label_column': 'label_column_here',
    'stopwords': [] #defaults,

}

prepare_config_default = {
    'dropna': True,
    'drop_duplicates': True,
    'drop_cols': ['col1','col2'],
    'mapping_data': {
        'col1': {'current':'new'},
        'col2': {},
    },
    'reduce_to_cols': ['col1','col2'],
    'drop_duplicates_on_col': ['col1','col2'],
}
################### Functions of preprocessing #########################
def __dropna(df):
    """Removes rows with null values from the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with null rows removed.
    """
    return df.dropna()

def __drop_duplicates(df):
    """Removes exact duplicate rows from the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with duplicate rows removed.
    """
    return df.drop_duplicates()

def __is_english(text):
    """Checks whether a text is written in English.

    Uses langdetect to determine the language and returns True only
    if the detected language is English.

    Parameters
    ----------
    text : str
        Text to check.

    Returns
    -------
    bool
        True if English, False otherwise or on detection error.
    """
    try:
        #languages = detect_langs(text)
        #print(f'{text}\n')
        language = detect(text)

        detection = (language not in filter_out_languages and language == 'en')
        if(detection):
            # matches = english_pattern.findall(text)
            # text = ''.join(matches)
            return detection # just one language and been english
        return False
    except LangDetectException:
        return False

def __filter_english_and_emoji(text):
    """Removes non-English characters while preserving emojis.

    Keeps only ASCII letters, digits, accented Spanish characters,
    whitespace, and emoji characters.

    Parameters
    ----------
    text : str
        Input text.

    Returns
    -------
    str
        Filtered text with only English characters and emojis.
    """

    english_pattern = set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzáéíóúüñÁÉÍÓÚÜÑ0123456789\s\'’$€()#@\+-=/ ') # accents for café

    filtered_text_with_emojis = ''.join([char for char in text if emoji.is_emoji(char) or char in english_pattern])

    return filtered_text_with_emojis

# Operation ON A COLUMN
def __filter_english(df, text_column):
    """Filters a DataFrame column to keep only English rows, then strips non-English chars.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    text_column : str
        Column to filter on.

    Returns
    -------
    pd.DataFrame
        DataFrame with only English rows, cleaned of non-English characters.
    """
    english_dataset = df[df[text_column].apply(__is_english)] # English detector. Only keeps col if is_english returns True
    english_dataset[text_column] = english_dataset[text_column].apply(__filter_english_and_emoji)# FROM the english text removes everything that it's not english or emoji.
    return english_dataset

def __drop_duplicates_on_column(df, duplicate_columns):
    """Drops duplicate rows based on specific columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    duplicate_columns : list[str]
        Column names to check for duplicates.

    Returns
    -------
    pd.DataFrame
        DataFrame with duplicates removed on specified columns.
    """
    for column in duplicate_columns:
        df = df.drop_duplicates(column)
    return df

def __mapping_col(df, mapping_data):
    """Maps column values using a provided mapping dictionary.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    mapping_data : dict
        Nested dict mapping column names to value mappings.

    Returns
    -------
    pd.DataFrame
        DataFrame with mapped values.
    """
    for map_col, mapping in mapping_data.items():
        df[map_col] = df[map_col].map(mapping)
    return df

def __clean_n(df, text_column):
    """Removes newline characters from a text column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    text_column : str
        Column to clean.

    Returns
    -------
    pd.Series
        Column with newlines removed.
    """
    return df[text_column].apply(lambda x: re.sub('\n', '', x))

def __clean_t(df, text_column):
    """Removes tab characters from a text column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    text_column : str
        Column to clean.

    Returns
    -------
    pd.Series
        Column with tabs removed.
    """
    return df[text_column].apply(lambda x: re.sub('\t', '', x))

def __remove_whitespaces(df, text_column):
    """Collapses multiple whitespace characters into a single space.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    text_column : str
        Column to clean.

    Returns
    -------
    pd.Series
        Column with normalized whitespace.
    """
    return df[text_column].apply(__txt_no_whitespace)

def __clean_links(df, text_column):
    """Removes URLs from a text column.

    Handles standard http/https URLs, malformed URLs, shortened t.co
    links, and uses the clean-text library for additional coverage.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    text_column : str
        Column to clean.

    Returns
    -------
    pd.Series
        Column with URLs removed.
    """
    #re.sub('http\S+', '', x)
    return df[text_column].apply(__txt_clean_links)

def __to_lowercase(df, text_column):
    """Converts a text column to lowercase.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    text_column : str
        Column to lowercase.

    Returns
    -------
    pd.Series
        Lowercase column.
    """
    return df[text_column].apply(__txt_to_lowercase)

def __fix_contractions(df, text_column):
    """Expands contractions in a text column (e.g. don't -> do not).

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    text_column : str
        Column to process.

    Returns
    -------
    pd.Series
        Column with expanded contractions.
    """
    return df[text_column].apply(__txt_contractions)

def __remove_stopwords(df, text_column, stwr):
    """Removes stopwords from a text column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    text_column : str
        Column to process.
    stwr : list[str]
        List of stopwords to remove.

    Returns
    -------
    pd.Series
        Column with stopwords removed.
    """
    return df[text_column].apply(lambda x:__txt_remove_stopwords(x, stwr))


def __separate_hashtags_mentions(df, text_column):
    """Extracts hashtags and mentions into separate columns, then removes them from text.

    Creates 'hashtags' and 'mentions' columns with comma-separated values,
    then strips them from the original text column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    text_column : str
        Column to extract from and clean.

    Returns
    -------
    pd.DataFrame
        DataFrame with new 'hashtags' and 'mentions' columns.
    """
    df['hashtags'] = df[text_column].apply(__txt_separate_hashtags)
    df['hashtags'] = df['hashtags'].apply(lambda x: ', '.join(x)) # from list to text separated by ,
    df['mentions'] = df[text_column].apply(__txt_separate_mentions)
    df['mentions'] = df['mentions'].apply(lambda x: ', '.join(x))
    #And removing them from the text
    df[text_column] = df[text_column].apply(lambda x: re.sub(r'#\w+|@\w+', '', x).strip())

    return df # Modifies more than a column

def __txt_to_lowercase(text):
    """Converts text to lowercase.

    Parameters
    ----------
    text : str
        Input text.

    Returns
    -------
    str
        Lowercase text.
    """
    return text.lower()

def __txt_no_whitespace(text):
    """Collapses multiple whitespace characters into a single space.

      Parameters
      ----------
      text : str
          Input text.

      Returns
      -------
      str
          Text with normalized whitespace.
      """
    return re.sub(r'\s+', ' ', text, flags=re.I)

def __txt_clean_links(text):
    """Removes URLs from text using multiple regex patterns and clean-text.

    Handles standard URLs, malformed URLs, shortened URLs (t.co),
    and URLs starting with www.

    Parameters
    ----------
    text : str
        Input text.

    Returns
    -------
    str
        Text with URLs removed.
    """
    # unsafe URLs
    text = re.sub(r'http?://\S+', '', text)
    # standard URLs
    text = re.sub(r'https?://\S+', '', text)
    # bad URLS https//t.co
    text = re.sub(r'https?\/+\S+', '', text)
    # if starts with www
    text = re.sub(r'www\.\S+', '', text)
    # shortened URLs (twitter uses it a lot)
    text = re.sub(r'\bt\.co\/\S+', '', text)

    # a more complex one, that will handle even more cases
    text = clean(text, fix_unicode=False, to_ascii=False, lower=False, normalize_whitespace=False,
                 no_punct=False,  no_urls=True,replace_with_url='') #default replace is not '' is <URL>
    return text

def __txt_separate_hashtags(text):
    """Extracts hashtags from text as a list.

    Parameters
    ----------
    text : str
        Input text.

    Returns
    -------
    list[str]
        List of hashtags (including #).
    """
    hashtags = re.findall(r'#\w+', text)
    return hashtags
def __txt_separate_mentions(text):
    """Extracts mentions from text as a list.

    Parameters
    ----------
    text : str
        Input text.

    Returns
    -------
    list[str]
        List of mentions (including @).
    """
    mentions = re.findall(r'@\w+', text)
    return mentions
def __txt_contractions(text):
    """Expands contractions in text (e.g. don't -> do not).

    Parameters
    ----------
    text : str
        Input text.

    Returns
    -------
    str
        Text with expanded contractions.
    """
    #text = re.sub(r"\'(\w[\w\s]+)\'", r"\1", text) # Avoid problems like 'Spanish Flu' --> \'spanish flu\'
    text = contractions.fix(text)
    #text = re.sub(r"\'s\b", "", text) # avoid possesive 's --> \'s
    return text

def __txt_remove_stopwords(text, stwr):
    """Removes stopwords from text.

    Parameters
    ----------
    text : str
        Input text.
    stwr : list[str]
        List of stopwords to remove.

    Returns
    -------
    str
        Text with stopwords removed.
    """
    word_list = text.split()
    word_list = [w for w in word_list if w not in stwr] # might change meaning. Trump has covid | Trump hasn't covid | Trump hadn't covid | Trump had covid --> [trump, covid]
    return " ".join(word_list)
####
def __txt_only_english(text):
    """Removes non-English characters from text via regex.

    Parameters
    ----------
    text : str
        Input text.

    Returns
    -------
    str
        Text with only English characters, digits, hashtags, and emojis.
    """
    return re.sub(r"[^a-z0-9#\sáéíóúüñÁÉÍÓÚÜÑ\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F700-\U0001F77F\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF\U00002702-\U000027B0\U000024C2-\U0001F251]", " ", text)
####

#### Prepare dataset

def __drop_cols(df, cols_to_drop):
    """Drops specified columns from the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    cols_to_drop : list[str]
        Column names to drop.

    Returns
    -------
    pd.DataFrame
        DataFrame without the dropped columns.
    """
    return df.drop(columns=cols_to_drop)

def __reduce_to_cols(df, cols_to_keep):
    """Keeps only specified columns from the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    cols_to_keep : list[str]
        Column names to keep.

    Returns
    -------
    pd.DataFrame
        DataFrame with only the specified columns.
    """
    return df[cols_to_keep]

# Operations on columns
def __prepare_dataset(dataset, prep_config: dict):
    """Applies dataset-level preparation steps before preprocessing.

    Operations include dropping columns, reducing to specific columns,
    dropping nulls, dropping duplicates, dropping duplicates on specific
    columns, and mapping label values.

    Parameters
    ----------
    dataset : pd.DataFrame
        Input DataFrame.
    prep_config : dict
        Preparation configuration with keys: drop_cols, reduce_to_cols,
        dropna, drop_duplicates, drop_duplicates_on_col, mapping_data.

    Returns
    -------
    pd.DataFrame
        Prepared DataFrame.
    """
    print(f'\n-------------------- Preparing dataset starts --------------------\n')

    if prep_config['drop_cols']:
        print(f'Dropping columns: {prep_config["drop_cols"]} \n')
        dataset = dataset.drop_cols(dataset, prep_config['drop_cols'])

    if prep_config['reduce_to_cols']:
        print(f'Reducing columns: {prep_config["reduce_to_cols"]} \n')
        dataset = dataset[prep_config['reduce_to_cols']]

    if prep_config['dropna']:
        print(f'Dropping nulls')
        dataset = __dropna(dataset)

    if prep_config['drop_duplicates']:
        print(f'Dropping duplicates df')
        dataset = __drop_duplicates(dataset)

    if prep_config['drop_duplicates_on_col']:
        print(f'Dropping duplicates on cols: {prep_config["drop_duplicates_on_col"]}')
        dataset = __drop_duplicates_on_column(dataset, prep_config["drop_duplicates_on_col"])

    if prep_config['mapping_data']:
        print(f'Mapping data: {prep_config["mapping_data"]}')
        dataset = __mapping_col(dataset, prep_config["mapping_data"])

    print(f'\n-------------------- Preparing dataset ends --------------------\n')
    return dataset

#### Preprocessing
# Operations on each text of a column
def __do_preprocess(dataset, config_dict, config_variables, text_column):
    """Applies a sequence of text preprocessing operations on a single column.

      Operations are applied conditionally based on the config_dict flags:
      filter_english, clean_n, clean_t, remove_whitespace, clean_links,
      lowercase, separate_hashtags_mentions, fix_contractions, remove_stopwords.

      Parameters
      ----------
      dataset : pd.DataFrame
          Input DataFrame.
      config_dict : dict
          Preprocessing configuration flags.
      config_variables : dict
          Variable config with 'stopwords' list.
      text_column : str
          Column to preprocess.

      Returns
      -------
      pd.DataFrame
          DataFrame with the preprocessed text column.
      """
    # filter english
    if (config_dict['filter_english']):
        print(f'Filtering english on {text_column}')
        dataset = __filter_english(dataset, text_column)
    # clean_n | clean_t
    if (config_dict['clean_n']):
        print(f'Cleaning new lines on {text_column}')
        dataset[text_column] = __clean_n(dataset, text_column)
    if (config_dict['clean_t']):
        print(f'Cleaning tabs on {text_column}')
        dataset[text_column] = __clean_t(dataset, text_column)
    # remove whitespaces
    if (config_dict['remove_whitespace']):
        print(f'Removing whitespaces on {text_column}')
        dataset[text_column] = __remove_whitespaces(dataset, text_column)
    # clean links
    if (config_dict['clean_links']):
        print(f'Cleaning links on {text_column}')
        dataset[text_column] = __clean_links(dataset, text_column)
    # lowercase
    if (config_dict['lowercase']):
        print(f'Lower case on {text_column}')
        dataset[text_column] = __to_lowercase(dataset, text_column)
    if (config_dict['separate_hashtags_mentions']):
        print(f'Separating #hashtags and @mentions on {text_column}')
        dataset = __separate_hashtags_mentions(dataset, text_column)
    # fix contractions
    if (config_dict['fix_contractions']):
        print(f'Fixing contractions on {text_column}')
        dataset[text_column] = __fix_contractions(dataset, text_column)
    # remove stopwords
    if (config_dict['remove_stopwords']):
        print(f'Removing stopwords on {text_column}')
        if (config_dict['custom_stopwords']):
            dataset[text_column] = __remove_stopwords(dataset, text_column, config_variables['stopwords'])
        else:
            dataset[text_column] = __remove_stopwords(dataset, text_column, stopwords)

    return dataset

# Recieves dataset
def preprocess(dataset, config_dict, config_variables, config_report, prep_config=None, report_output_path='./preprocessing_output/', report_title='Preprocessing Report',):
    """This is the point of entry for the preprocessing pipeline.

    Optionally prepares the dataset (drop cols, map labels, etc.), then
    applies text preprocessing on the title and content columns based on
    the provided configuration.

    Parameters
    ----------
    dataset : pd.DataFrame
        Raw input DataFrame.
    config_dict : dict
        Preprocessing configuration flags (lowercase, filter_english, etc.).
    config_variables : dict
        Variable config with 'title_column', 'content_text_column',
        'label_column', and 'stopwords'.
    prep_config : dict, optional
        Preparation config for dataset-level operations before preprocessing.

    Returns
    -------
    pd.DataFrame or None
        Preprocessed DataFrame, or None if config_variables is missing.
    """
    if not config_dict:
        print(f'Using default config --> check_config()')
        config_dict = preprocess_config_default
    if not config_variables:
        print(f'Fill and send in params (** at least text_column) {check_variables()}')
        return None

    if (config_dict['generate_report']):
        create_report(dataset,text_column=config_variables['content_text_column'], label_column=config_variables['label_column'], unique_cols=config_report['unique_cols'], report_output_path=report_output_path, report_title=report_title)
    print(f'\n-------------------- Preprocessing starts --------------------\n')

    if (config_dict['prepare_dataset']):
        if (prep_config):
            print(f'Prepare dataset \n')
            dataset = __prepare_dataset(dataset, prep_config)
        else:
            print(f'prep_config is None: {prep_config}')

    if config_variables['title_column']:
        dataset = __do_preprocess(dataset, config_dict, config_variables, text_column=config_variables['title_column'])

    if config_variables['content_text_column']:
        dataset = __do_preprocess(dataset, config_dict, config_variables, text_column=config_variables['content_text_column'])

    print(f'\n-------------------- Preprocessing ends --------------------\n')

    return dataset


def check_preprocess_config():
    """Returns the default preprocessing configuration dictionary.

    Returns
    -------
    dict
        Default config with all preprocessing flags.
    """
    return preprocess_config_default

def check_variables():
    """Returns the default variables configuration dictionary.

      Returns
      -------
      dict
          Default variable config with column names and stopwords.
      """
    return preprocess_config_variables_default

def check_prepare_config():
    """Returns the default prepare configuration dictionary.

    Returns
    -------
    dict
        Default config for dataset preparation operations.
    """
    return prepare_config_default

def help():
    """Prints usage help showing required dictionaries and prepare config.

    Returns
    -------
    None
        Prints to stdout.
    """
    print(f'Dicts required: ---- \n {check_preprocess_config()} \n ---- \n {check_variables()} \n ----')
    print(f'You can apply operations on the dataset BEFORE starting the preprocessing. In preprocess config mark prepare_dataset and fill this (None = skip): {check_prepare_config()}')

# ------------------------- Report --------------------------
def __get_dataset_info(data):
    """Returns a text summary of the DataFrame (NaN counts, shape, axes).

    Parameters
    ----------
    data : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    str
        Formatted dataset info string.
    """
    info = f'NaN:\n{data.isna().sum().to_string()} \n'
    info += f'Shape: {data.shape} \n'
    info += f'Axes: {data.axes} \n'

    return info

def __get_unique_cols(data, unique_cols):
    """Returns unique values for specified columns.

    Parameters
    ----------
    data : pd.DataFrame
        Input DataFrame.
    unique_cols : list[str]
        Columns to inspect.

    Returns
    -------
    str
        Formatted string of unique values per column.
    """
    unique_info = ''
    if unique_cols:
        for i in unique_cols:
            unique_info += f'{i}:{data[f'{i}'].unique()}\n'

    return unique_info

def __analyze_text(df_text_column):
    """Analyzes each text row for language, emojis, and special characters.

    Parameters
    ----------
    df_text_column : pd.Series
        Text column to analyze.

    Returns
    -------
    tuple[pd.DataFrame, list]
        Analysis DataFrame with detected languages, emojis, special chars,
        and list of texts that failed language detection.
    """
    weird_text = []
    df_info = pd.DataFrame( { 'Detected Language (langdetect)': [],
                     'Detected Languages with Confidence (langdetect)': [],
                     'Detected Language (langid)': [],
                     'Language Confidence (langid)': [],
                     'Emojis': [],
                     'Special Characters': []
                     })
    for index, text in df_text_column.items():
        text = str(text)
        if text.strip(): # text is empty or only contains whitespace
            # Language detection
            try:
                detected_language = detect(text)
                detected_languages = detect_langs(text)
            except Exception as e:
                #print(f'\n\n\n{text}\n\n\n')
                weird_text.append(text) # For later checking weirds shape
                detected_language = None
                detected_languages = None
            langid_language, langid_confidence = langid.classify(text)

            # Emoji
            emojis = [char for char in text if char in emoji.EMOJI_DATA]

            # Special characters detection
            special_characters = re.findall(r'[^\w\s]', text)
            row = pd.DataFrame({
                'Detected Language (langdetect)': [detected_language],
                'Detected Languages with Confidence (langdetect)': [detected_languages],
                'Detected Language (langid)': [langid_language],
                'Language Confidence (langid)': [langid_confidence],
                'Emojis': [emojis],
                'Special Characters': [special_characters]
            })
            df_info = pd.concat([df_info, row], ignore_index=True)

    return df_info, weird_text

def __get_lang_emoji_rares_info(data, text_column):
    """Returns a summary of languages, emojis, and rare characters found in the text.

    Parameters
    ----------
    data : pd.DataFrame
        Input DataFrame.
    text_column : str
        Text column to analyze.

    Returns
    -------
    str
        Formatted summary of unique languages, emojis, special characters,
        and texts that failed detection.
    """

    df_analysis, weird_text = __analyze_text(data[text_column])

    #df_results = pd.DataFrame(df_analysis.tolist())

    unique_results = df_analysis.apply(lambda x: x.explode().unique())

    return f'\n Languages {unique_results[0]} \n Emojis {unique_results[4]} \n Special Characters {unique_results[5]} \n\n Weird text: {weird_text}'

def __get_line_length_distribution_and_stopwords(data, text_column, stwr):
    """Returns unique word counts with and without stopwords.

    Parameters
    ----------
    data : pd.DataFrame
        Input DataFrame.
    text_column : str
        Text column to analyze.
    stwr : list[str]
        Stopwords list to exclude.

    Returns
    -------
    str
        Formatted string with total unique word counts.
    """

    # data[text_column] = data[text_column].apply(lambda x: re.sub('\n', '', x))
    # data[text_column] = data[text_column].apply(lambda x: re.sub('\t', '', x))
    # data[text_column] = data[text_column].apply(lambda x: re.sub('https?://\S+', '', x))
    #
    # stats_df = pd.DataFrame()
    # stats_df['Words'] = data[text_column].apply(lambda x: len(x.split()))
    #
    #
    # plt.hist(stats_df['Words'], bins=50, histtype='step', linewidth=1)
    # #sns.histplot(stats_df['Words'], bins=50, kde=True, color='blue')
    # plt.xlabel('Number of Words per Line')
    # plt.ylabel('Frequency')
    # plt.title('Distribution of Line Length', fontweight='bold')
    # plt.xticks(range(0, 5, 50))
    # plt.tight_layout()
    #
    # buf = BytesIO()
    # plt.savefig(buf, format="png", bbox_inches="tight")

    text = ' '.join(data[text_column])

    # all words in these lines (no stopwords)
    word_nostopword = [word for word in text.split() if word not in stwr]

    # unique words in all lines
    stwr_info = f'\n Total number of unique words (including stopwords): {len(set(text.split()))} \n'
    stwr_info += f' \n Total number of unique words (excluding stopwords): {len(set(word_nostopword))} \n'
    #base64.b64encode(buf.getvalue()).decode("utf-8"),
    return stwr_info


def __get_label_distribution(df, label_column):
    """Generates a bar plot of label distribution.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    label_column : str
        Column containing labels.

    Returns
    -------
    str
        Base64-encoded PNG image of the label distribution plot.
    """
    fig, ax = plt.subplots()
    fig.set_size_inches(20, 8)
    sns.countplot(x = f'{label_column}', data = df)
    ax.set_xlabel(f'{label_column}', fontsize=15)
    ax.set_ylabel('Count', fontsize=15)
    ax.set_title(f'{label_column} Count Distribution', fontsize=15)
    ax.tick_params(labelsize=15)
    sns.despine()

    return utilplots.plot_to_base64()

def __do_part_of_speech(text):
    """Returns NLTK POS tags for a text string.

    Parameters
    ----------
    text : str
        Input text.

    Returns
    -------
    list[tuple]
        List of (word, POS tag) tuples.
    """
    return nltk.pos_tag(nltk.word_tokenize(text))

def __get_part_of_speech_distribution(data, text_column):
    """Generates a bar plot of POS tag distribution across all texts.

    Parameters
    ----------
    data : pd.DataFrame
        Input DataFrame.
    text_column : str
        Text column to analyze.

    Returns
    -------
    str
        Base64-encoded PNG image of the POS distribution plot.
    """
    df_dist = pd.DataFrame({})
    df_dist['pos_tags'] = data[text_column].apply(__do_part_of_speech) # !!!

    all_pos_tags = [tag for tags in df_dist['pos_tags'] for _, tag in tags] # import string , tag.isalpha() for removing '.' , '#', ':' etc.
    pos_counts = Counter(all_pos_tags)
    pos_data = pd.DataFrame(pos_counts.items(), columns=['POS', 'Count'])

    plt.figure(figsize=(8, 10))
    sns.barplot(data=pos_data, y='POS', x='Count', palette='viridis')
    plt.title('POS Tag Distribution')
    plt.tight_layout()

    return utilplots.plot_to_base64()

'''
This function is called before the preprocess one
'''
def create_report(data, text_column, label_column,unique_cols, report_title='Preprocessing Report', report_output_path='./preprocessing_output/', stwr=stopwords):
    """Generates and renders the HTML preprocessing report.

    Collects dataset info, unique columns, language/emoji analysis,
    label distribution, POS distribution, and stopwords info, then
    assembles them into a ReportEngine template.

    Parameters
    ----------
    data : pd.DataFrame
        Input DataFrame to report on.
    text_column : str
        Text column for language/POS/stopword analysis.
    label_column : str
        Label column for distribution plot.
    unique_cols : list[str]
        Columns to list unique values for.
    report_title : str
        Title for the report.
    report_output_path : str
        Directory to save the report.
    stwr : list[str]
        Stopwords list for analysis.

    Returns
    -------
    None
        Writes HTML report to report_output_path.
    """
    data[text_column] = data[text_column].dropna()
    # dataset sample
    dataset_sample = data.head()
    # dataset.info
    dataset_info = __get_dataset_info(data)
    # unique cols
    unique_cols_info = __get_unique_cols(data, unique_cols)
    # languague, emoji and rare characters find
    lec_info = __get_lang_emoji_rares_info(data, text_column)
    # label distribution
    b64_label_dist = __get_label_distribution(data, label_column)
    # POS distribution
    b64_pos_dist = __get_part_of_speech_distribution(data, text_column)
    # stopwords
    stwr_info = __get_line_length_distribution_and_stopwords(data, text_column,stwr)


    report = ReportEngine(report_title,output_path=report_output_path)

    report.add_label(report_title)

    report.add_section(report_title,title='Dataset Sample')
    report.add_df_as_table(report_title, 'Dataset Sample', dataset_sample)

    report.add_section(report_title,title='Dataset Info')
    report.add_text(report_title,section_title='Dataset Info',text=dataset_info)

    report.add_section(report_title,title='Unique Columns')
    report.add_text(report_title, section_title='Unique Columns', text=unique_cols_info)

    report.add_section(report_title, title='Language, Emoji and other rare characeters')
    report.add_text(report_title, section_title='Language, Emoji and other rare characeters', text=lec_info)

    report.add_section(report_title,title='Labels Distribution')
    report.add_image(report_title, section_title='Labels Distribution', data=b64_label_dist)

    report.add_section(report_title,title='POS Distribution')
    legend_for_pos = '''
                CC - Conjunction <br>
                CD - Number <br>
                DT - Determiner <br>
                EX - Existential <br>
                FW - Foreign word <br>
                IN - Preposition <br>
                JJ / JJR / JJS - Adjective / Comparative / Superlative <br>
                NN / NNS / NNP / NNPS - Noun singular/plural / Proper noun <br>
                PRP / PRP$ - Pronoun / Possessive pronoun <br>
                RB / RBR / RBS - Adverb / Comparative / Superlative <br>
                VB / VBD / VBG / VBN / VBP / VBZ - Verb forms <br>
                MD - Modal <br>
                POS - Possessive ending <br>
                RP - Particle <br>
                TO - To <br>
                UH - Interjection <br>
                WDT / WP / WP$ / WRB - Wh-determiners/pronouns/adverb <br>
                ---- <br>
                Others: <br>
                .     - Sentence-ending punctuation (. ! ?) <br>
                ,     - Comma <br>
                :     - Colon or semicolon <br>
                #     - Pound sign <br>
                ''    - Closing quotation <br>
                ``    - Opening quotation <br>
                -LRB- - Left bracket ( [ <br>
                -RRB- - Right bracket ) ] <br>
    '''
    report.add_image(report_title, section_title='POS Distribution', data=b64_pos_dist,legend=legend_for_pos)

    report.add_section(report_title,title='Stopwords')
    report.add_text(report_title, section_title='Stopwords', text=stwr_info)

    report.render()



    # html_content = f"""
    # <!DOCTYPE html>
    # <html>
    # <head>
    #     <title>>Preprocess Report</title>
    #     <style>
    #         body {{
    #             font-family: Arial;
    #             margin: 0;
    #             padding: 0;
    #             display: flex;
    #             flex-direction: column;
    #             align-items: center;
    #             justify-content: center;
    #             min-height: 100vh;
    #             box-sizing: border-box;
    #         }}
    #         .section {{
    #             margin-bottom: 20px;
    #             width: 80%;
    #             text-align: center;
    #         }}
    #         img {{
    #             max-width: 100%;
    #             height: auto;
    #             display: block;
    #             margin: 0 auto;
    #         }}
    #         @page {{
    #             size: A4;
    #             margin: 1cm;
    #         }}
    #     </style>
    # </head>
    # <body>
    #     <h1>Preprocess Report</h1>
    #     {dataset_sample}
    #     <div class="section">
    #         <h2>Dataset Info</h2>
    #         <p>{re.sub(r'\n', '<br>', dataset_info)}</p>
    #     </div>
    #     <div class="section">
    #         <h2>Unique values</h2>
    #         <p>{re.sub(r'\n', '<br>', unique_cols_info)}</p>
    #     </div>
    #     <div class="section">
    #         <h2>Languages, emojis and strange characters</h2>
    #         <p>{re.sub(r'\n', '<br>', lec_info)}</p>
    #     </div>
    #     <div class="section">
    #         <h2>Label distribution</h2>
    #         <img src="data:image/png;base64,{label_dist}">
    #     </div>
    #     <div class="section">
    #         <h2>Part of speech distribution (all columns) </h2>
    #         <img src="data:image/png;base64,{pos_dist}">
    #
    #         <p>POS Tag Abbrv: <br>
    #             CC - Conjunction <br>
    #             CD - Number <br>
    #             DT - Determiner <br>
    #             EX - Existential <br>
    #             FW - Foreign word <br>
    #             IN -Preposition <br>
    #             JJ / JJR / JJS - Adjective / Comparative / Superlative <br>
    #             NN / NNS / NNP / NNPS - Noun singular/plural / Proper noun <br>
    #             PRP / PRP$ - Pronoun / Possessive pronoun <br>
    #             RB / RBR / RBS - Adverb / Comparative / Superlative <br>
    #             VB / VBD / VBG / VBN / VBP / VBZ - Verb forms <br>
    #             MD - Modal <br>
    #             POS - Possessive ending <br>
    #             RP - Particle <br>
    #             TO - To <br>
    #             UH - Interjection <br>
    #             WDT / WP / WP$ / WRB - Wh-determiners/pronouns/adverb <br>
    #             ---- <br>
    #             Others: <br>
    #             .     - Sentence-ending punctuation (. ! ?) <br>
    #             ,     - Comma <br>
    #             :     - Colon or semicolon <br>
    #             #     - Pound sign <br>
    #             ''    - Closing quotation <br>
    #             ``    - Opening quotation <br>
    #             -LRB- - Left bracket ( [ <br>
    #             -RRB- - Right bracket ) ] <br>
    #         </p>
    #     </div>
    #
    #     <div class="section">
    #         <h2>Stopwords distribution</h2>
    #         <p>{re.sub(r'\n', '<br>', stwr_info)}</p>
    #
    #     </div>
    #     </div>
    # </body>
    # </html>
    # """
    # path_to_save = f'./preprocessing_output/preprocessing_report_{report_name}.html'
    #
    # with open(path_to_save, "w", encoding='utf-8') as f:
    #     f.write(html_content)
    #
    # print(f'Report saved to {path_to_save}')



