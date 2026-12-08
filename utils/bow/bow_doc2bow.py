from gensim.corpora.dictionary import Dictionary

def bag_of_words(text):
    """Converts tokenized text to a bag-of-words representation.

    Parameters
    ----------
    text : list[list[str]]
        List of tokenized documents.

    Returns
    -------
    list[list[tuple]]
        Bag-of-words corpus (list of term-frequency tuples per document).
    """
    dictionary = Dictionary(text)
    return [dictionary.doc2bow(doc) for doc in text]