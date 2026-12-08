import re
import spacy
from spacy.tokenizer import _get_regex_pattern

nlp = spacy.load('en_core_web_sm')
re_token_match = _get_regex_pattern(nlp.Defaults.token_match)
re_token_match = fr'({re_token_match}|#\S+|\w+-\w+)'
nlp.tokenizer.token_match = re.compile(re_token_match).match

def lemmatize(tokens):
    """Lemmatizes a list of tokens using spaCy.

    Hashtags are preserved as-is (not lemmatized).

    Parameters
    ----------
    tokens : list[str]
        Input tokens.

    Returns
    -------
    list[str]
        Lemmatized tokens.
    """
    doc = nlp(" ".join(tokens))
    return [token.lemma_ if not token.text.startswith('#') else token.text for token in doc]