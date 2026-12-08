from sklearn.feature_extraction.text import TfidfVectorizer

def tfidf_vectorize(text):
    """Fits and transforms text into TF-IDF features.

    Parameters
    ----------
    text : iterable of str
        Raw text documents.

    Returns
    -------
    scipy.sparse.csr_matrix
        TF-IDF feature matrix.
    """
    vectorizer = TfidfVectorizer(sublinear_tf=True)
    return vectorizer.fit_transform(text)