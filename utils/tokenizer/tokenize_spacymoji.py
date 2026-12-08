import re

import spacy
from spacymoji import Emoji
from spacy.language import Language
from spacy.tokenizer import _get_regex_pattern
from spacy.util import registry



nlp = spacy.load("en_core_web_sm")


re_token_match = _get_regex_pattern(nlp.Defaults.token_match)
re_token_match = fr'({re_token_match}|#\S+|\w+-\w+)'
nlp.tokenizer.token_match = re.compile(re_token_match).match


@Language.factory("emojis_6")
def create_emoji_component(nlp, name):
    """Factory for the spaCy emoji pipeline component.

    Parameters
    ----------
    nlp : spacy.Language
        The spaCy language pipeline.
    name : str
        Component name.

    Returns
    -------
    Emoji
        spaCy emoji recognition component.
    """
    return Emoji(nlp)


nlp.add_pipe("emojis_6", first=True)

def tokenize(nlp,text):
    """Tokenizes text using the spaCy pipeline with emoji support.

    Parameters
    ----------
    nlp : spacy.Language
        The spaCy language pipeline.
    text : str
        Input text.

    Returns
    -------
    list[str] or None
        List of token strings, or None if text is empty.
    """
    if text:
        doc = nlp(text)
        return [token.text for token in doc]

def tokenize_spacymoji(data, text_col):
    """Applies spaCy tokenization with emoji support to a DataFrame column.

    Parameters
    ----------
    data : pd.DataFrame
        Input DataFrame.
    text_col : str
        Column to tokenize (modified in place).

    Returns
    -------
    pd.DataFrame
        DataFrame with tokenized column.
    """
    data[text_col] = data[text_col].apply(lambda text: tokenize(nlp,text))

    return data
