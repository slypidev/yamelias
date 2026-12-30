# Limits and things to keep in mind

What yamelias does not do yet, or does in a way that may surprise you. The [README](README.md) explains how to use it.

## Languages

**Cleaning**

| What | Keep in mind |
|---|---|
| Negations | Only German, English, Spanish, French, Italian and Portuguese have a built-in list. For any other language, write your own in `keep_negations`, or its stopword list may remove words such as "not". The tool warns you. |
| Contractions | Built in for English only. Write your own for other languages in `fix_contractions`. |
| Letters in English | `language: en` keeps only the letters A-Z, digits, apostrophes and emojis, so "café" becomes "caf". `filter_language: false` keeps every character, but also punctuation and texts in other languages. |
| Language filter | Very short texts are always kept. Texts that mix languages may be kept or dropped, and `fasttext` only reads the first 500 characters. |

**The other steps** do not have a `language` option, and their default models are made for English:

| Step | Change this for other languages |
|---|---|
| Topic modeling | `spacy_model` |
| Classification | The model of `SentenceTransformerVectorizer`, if you use it |
| LLM | `base_model` |
| RAG | The embedding and reranker models, if you use them |

yamelias does not check that a model knows the language of your texts.

**Writing systems.** Word clouds, RAG word search and the classifiers split texts into words by their letters. This works for the languages that separate words with spaces, such as Spanish, Russian, Hindi or Arabic. Keep in mind:

| Texts | What happens |
|---|---|
| Chinese, Japanese and Thai | They have no spaces between words, so a whole sentence can count as one word. Stopwords, and cutting texts into pieces for RAG, do not work well either. |
| Turkish capitals | Only the cleaning turns I into ı: the other steps turn it into i. |

**Drawing word clouds.** The default font has no Arabic, Hebrew, Hindi, Chinese, Japanese or Thai letters. Choose a font file of that language with `font_path`; it must exist on the computer that draws the images, also in Colab. Arabic, Hebrew, Hindi and Thai also need a Pillow library with `raqm`, which joins and orders the letters, and the usual one for Windows does not have it. The tool warns you about both. The word counts are right in any case.

**What was made before this support.** A saved RAG index of texts in those languages must be built again; the tool warns you. Saved classifiers keep splitting words as when they were trained.

## Results

- RAG answers read better on the original text than on cleaned text, because the cleaning removes stopwords and punctuation.
- The prompt benchmark can give different answers each time when `temperature` is above 0.
- Very small labels weaken the scores: look at the warnings about them before trusting a result.

## Running it

- The first cleaning that removes stopwords downloads the word lists of NLTK, if they are not installed.
- Steps that use Hugging Face models contact its site, even when the model is already downloaded. Set `HF_HUB_OFFLINE=1` to stop it.
- A run that fails can leave an empty output folder.
- `yamelias-report compare` compares runs of a pipeline. It does not find the models in a folder written by `yamelias-classify`.
- Storage in MySQL has not been tested against a real server.
