from utils.bow import bow_doc2bow as bow
from utils.lemmatizer import lemmatize_spacy as lemma
from utils.tokenizer import tokenize_spacymoji as toke
from utils.vectorizer import tfidf_vectorizer as vecto

operations_options_default = {
    'bag_of_words': False,
    'lemmatize': False,
    'tokenizer': False,
    'tfidf_vectorizer': False,
}

def __bag_of_words(text):
    """Applies bag-of-words conversion to tokenized text.

    Parameters
    ----------
    text : list[str]
        Tokenized text.

    Returns
    -------
    list[tuple] or None
        BoW representation, or None if text is empty.
    """
    if text:
        return bow.bag_of_words(text)

def __lemmatize_spacy(text):
    """Applies spaCy lemmatization to tokenized text.

    Parameters
    ----------
    text : list[str]
        Tokenized text.

    Returns
    -------
    list[str] or None
        Lemmatized tokens, or None if text is empty.
    """
    if text:
        return lemma.lemmatize(text)

def __tokenize_spacymoji(data, token_column):
    """Applies spaCy tokenization with emoji support to a DataFrame column.

    Parameters
    ----------
    data : pd.DataFrame
        Input DataFrame.
    token_column : str
        Column to tokenize.

    Returns
    -------
    pd.DataFrame
        DataFrame with tokenized column.
    """
    return toke.tokenize_spacymoji(data, token_column)

def __tfidf_vectorizer(text):
    """Applies TF-IDF vectorization to tokenized text.

    Parameters
    ----------
    text : list[str]
        Tokenized text.

    Returns
    -------
    scipy.sparse matrix or None
        TF-IDF features, or None if text is empty.
    """
    if text:
        return vecto.tfidf_vectorize(text)

def prepare_processed_data(data, token_columns, operations_option):
    """Applies a sequence of NLP operations on specified DataFrame columns.

    Operations are applied conditionally: tokenize, bag_of_words,
    lemmatize, tfidf_vectorizer.

    Parameters
    ----------
    data : pd.DataFrame
        Input DataFrame.
    token_columns : list[str]
        Columns to process.
    operations_option : dict
        Flags for each operation (tokenizer, bag_of_words,
        lemmatize, tfidf_vectorizer).

    Returns
    -------
    pd.DataFrame
        DataFrame with processed columns.
    """

    for token_column in token_columns:

        if operations_option['tokenizer']:
            print(f'[{token_column}] Tokenizing...')
            data = __tokenize_spacymoji(data, token_column)
            print(f'[{token_column}] Tokenization done')
        if operations_option['bag_of_words']:
            print(f'[{token_column}] Bag of words...')
            data[token_column] = data[token_column].apply(__bag_of_words)
            print(f'[{token_column}] Bag of words done')

        if operations_option['lemmatize']:
            print(f'[{token_column}] Lemmatizing...')
            data[token_column] = data[token_column].apply(__lemmatize_spacy)
            print(f'[{token_column}] Lemmatization done')
        if operations_option['tfidf_vectorizer']:
            print(f'[{token_column}] Tfidf vectorizer...')
            data[token_column] = data[token_column].apply(__tfidf_vectorizer)
            print(f'[{token_column}] Tfidf vectorization done')

    return data




def check_operations_options():
    """Returns the default operations options dictionary.

    Returns
    -------
    dict
        Default config with all operation flags set to False.
    """
    return operations_options_default