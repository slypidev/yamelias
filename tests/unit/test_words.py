"""Splitting texts into words and sentences in any script, and the steps that use it."""

import json
import pickle
import re
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction import text as sklearn_text

from yamelias.classification.pipeline import VECTORIZER_MAP
from yamelias.core.config import RAGChunkingConfig, RAGConfig, WordcloudConfig
from yamelias.core.errors import ConfigError
from yamelias.core.words import has_word, split_sentences, split_tokens, split_words
from yamelias.llm.benchmark import _token_f1
from yamelias.llm.formatting import parse_predicted_label
from yamelias.rag.chunker import chunk_text
from yamelias.rag.store import TfidfChunkEmbedder, tokenize_for_retrieval
from yamelias.report.wordclouds import check_drawing, count_words, generate_wordclouds

# How each step split words before they shared one module: languages that worked must not change.
OLD_WORDS = re.compile(r"[^\W\d_]{2,}|[0-9]{2,}")
OLD_TOKENS = re.compile(r"(?u)\b\w\w+\b")
UNCHANGED = (
    "Breaking: COVID19 isn't foo_bar, 5G or a 2024 l33t #tag @user_1 https://t.co/x1",
    "I ❤️ this 1️⃣ ok️ 👩‍👩‍👧 naïve café x² ½ ①② __init__ a_b _ 1 22 a",
    "El niño está en España; ¿qué más? L'été, Straße, Ελλάδα και Москва, Łódź",
    "",
)
WORDS = {
    "Hindi": ("हिंदी में समाचार", ["हिंदी", "में", "समाचार"]),
    "one letter and its vowel": ("माँ", ["माँ"]),
    "Arabic with vowels": ("كَتَبَ الوَلَدُ", ["كَتَبَ", "الوَلَدُ"]),
    "Hebrew with vowels": ("שָׁלוֹם", ["שָׁלוֹם"]),
    "invisible joiners": ("उन्\u200dहोंने می\u200cروم", ["उन्होंने", "میروم"]),
    "capital of a dotted i": ("İstanbul", ["istanbul"]),
    "separate accents": (unicodedata.normalize("NFD", "Está CAFÉ"), ["está", "café"]),
}


class Splitting(unittest.TestCase):
    def test_texts_that_worked_give_the_same(self) -> None:
        for text in UNCHANGED:
            with self.subTest(text=text):
                self.assertEqual(split_words(text, min_digits=2), OLD_WORDS.findall(text.lower()))
                self.assertEqual(split_tokens(text), OLD_TOKENS.findall(text))

    def test_words_keep_their_marks(self) -> None:
        for name, (text, words) in WORDS.items():
            words = [unicodedata.normalize("NFC", word) for word in words]
            with self.subTest(name):
                self.assertEqual(split_words(text), words)
                self.assertEqual(split_tokens(text.lower()), words)

    def test_whole_words(self) -> None:
        cases = {
            ("real", "It is REAL."): True,
            ("real", "partially_real unreal"): False,
            ("ok", "ok\ufe0f"): True,
            ("a-a", "xa-a-a"): True,  # the second one overlaps the first, which is inside a word
            ("सम", "समाचार"): False,
            ("सम", "समाचार सम"): True,
            ("", "का"): False,
            ("c++", "I like C++"): True,
        }
        for (word, text), found in cases.items():
            with self.subTest(word=word, text=text):
                self.assertIs(has_word(text, word), found)
                if not re.search("[\u0900-\u097f]", text):  # as it was before
                    old = re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE)
                    self.assertIs(old is not None, found)

    def test_an_empty_word_is_never_found(self) -> None:
        for word in ("", " ", "\t\n", "\u200d"):
            for text in (" hello", "", "  ", "a  b"):
                with self.subTest(word=ascii(word), text=text):
                    self.assertIs(has_word(text, word), False)

    def test_whole_words_written_in_another_form(self) -> None:
        for one, other in (("NFC", "NFD"), ("NFD", "NFC")):
            with self.subTest(text=one, word=other):
                word = unicodedata.normalize(other, "café")
                self.assertIs(has_word(unicodedata.normalize(one, "un CAFÉ solo"), word), True)
                self.assertIs(has_word(unicodedata.normalize(one, "cafés"), word), False)
                self.assertIs(has_word(unicodedata.normalize(one, "café"), "cafe"), False)
        self.assertIs(has_word("उन्\u200dहोंने कहा", "उन्होंने"), True)
        for text, word in (("İstanbul", "istanbul"), ("İstanbul".lower(), "istanbul"), ("istanbul", "İstanbul".lower())):
            with self.subTest(text=ascii(text), word=ascii(word)):
                self.assertIs(has_word(text, word), True)

    def test_numbers_are_optional(self) -> None:
        for text in ("ab 7 42", "añ 7 42"):
            word = text[:2]
            self.assertEqual(split_words(text), [word])
            self.assertEqual(split_words(text, min_digits=1), [word, "7", "42"])
            self.assertEqual(split_words(text, min_digits=2), [word, "42"])

    def test_sentences(self) -> None:
        self.assertEqual(split_sentences("One. Two? 3.5 is\nthree! "), ["One.", "Two?", "3.5 is", "three!"])
        self.assertEqual(split_sentences("यह एक है। यह दो है।"), ["यह एक है।", "यह दो है।"])
        self.assertEqual(split_sentences("هل هذا؟ نعم."), ["هل هذا؟", "نعم."])


class StepsUseIt(unittest.TestCase):
    HINDI = "हिंदी में समाचार"

    def test_word_clouds(self) -> None:
        clouds = count_words(pd.DataFrame({"content": [self.HINDI]}), WordcloudConfig(per_label=False))
        self.assertEqual(sorted(clouds[0].frequencies), sorted(self.HINDI.split()))

    def test_rag_words_sentences_and_llm_scores(self) -> None:
        self.assertEqual(tokenize_for_retrieval(f"{self.HINDI} 42 7"), [*self.HINDI.split(), "42"])
        config = RAGChunkingConfig(strategy="sentences", chunk_size=10, chunk_overlap=0, min_chunk_chars=1)
        sentence = "यह एक बहुत लंबा वाक्य है।"
        self.assertEqual(chunk_text(f"{sentence} {sentence}", config), [sentence, sentence])
        # The same letters with other vowels are another word.
        self.assertEqual(_token_f1("काम", "कम"), 0.0)
        self.assertEqual(_token_f1("काम 7", "काम 7"), 1.0)

    def test_a_label_is_not_found_inside_another_word(self) -> None:
        self.assertIsNone(parse_predicted_label("यह समाचार है", ["सम", "गलत"]))
        self.assertEqual(parse_predicted_label("यह गलत है", ["सम", "गलत"]), "गलत")

    def test_classifiers(self) -> None:
        for name in ("TfidfVectorizer", "CountVectorizer", "HashingVectorizer"):
            with self.subTest(name):
                vectorizer = clone(VECTORIZER_MAP[name]())
                self.assertEqual(vectorizer.build_analyzer()(self.HINDI), self.HINDI.split())
                self.assertEqual(set(vectorizer.get_params()), set(getattr(sklearn_text, name)().get_params()))
                # What the user chooses still wins.
                self.assertEqual(vectorizer.set_params(token_pattern=r"\d+").build_analyzer()("a1 b22"), ["1", "22"])
                vectorizer.set_params(tokenizer=str.split, token_pattern=None)
                self.assertEqual(vectorizer.build_analyzer()("a b"), ["a", "b"])

    def test_classifiers_give_the_same_numbers_as_scikit_learn(self) -> None:
        texts = [text for text in UNCHANGED if text]
        for options in ({}, {"ngram_range": (1, 2)}, {"analyzer": "char_wb", "ngram_range": (2, 3)}):
            ours = VECTORIZER_MAP["TfidfVectorizer"](**options)
            theirs = sklearn_text.TfidfVectorizer(**options)
            result, expected = ours.fit_transform(texts), theirs.fit_transform(texts)
            self.assertEqual(ours.vocabulary_, theirs.vocabulary_)
            self.assertEqual((result != expected).nnz, 0)
            loaded = pickle.loads(pickle.dumps(ours))
            self.assertEqual((loaded.transform(texts) != theirs.transform(texts)).nnz, 0)


class SavedRagIndexes(unittest.TestCase):
    def test_an_index_with_other_words_asks_to_be_built_again(self) -> None:
        saved = json.loads(json.dumps(TfidfChunkEmbedder.fit(["some words"]).to_dict()))
        with self.assertNoLogs("yamelias", level="WARNING"):
            TfidfChunkEmbedder.from_dict(saved)
        del saved["words_version"]  # as saved before
        with self.assertLogs("yamelias", level="WARNING") as logs:
            self.assertEqual(TfidfChunkEmbedder.from_dict(saved).vocabulary, {"some": 0, "words": 1})
        self.assertIn("Build it again", logs.output[0])

    def test_the_default_rag_settings_find_hindi_words(self) -> None:
        self.assertEqual(RAGConfig().embedding.backend, "tfidf")
        embedder = TfidfChunkEmbedder.fit(["यह समाचार है", "एक किताब"])
        scores = (embedder.transform_csr(["यह समाचार है", "एक किताब"]) @ embedder.transform_csr(["समाचार"]).T).toarray()
        self.assertGreater(scores[0, 0], 0)
        self.assertEqual(scores[1, 0], 0)


class WordcloudFonts(unittest.TestCase):
    def check(self, text: str, *, raqm: bool = False, **options) -> str:
        """Return the warnings of the check."""
        config = WordcloudConfig(per_label=False, width=120, height=100, **options)
        clouds = count_words(pd.DataFrame({"content": [text]}), config)
        with (
            mock.patch("PIL.features.check", return_value=raqm),
            mock.patch("yamelias.report.wordclouds._draw"),
            self.assertLogs("yamelias", level="WARNING") as logs,
        ):
            from yamelias.report.wordclouds import _LOGGER

            _LOGGER.warning("so that there is always one")
            check_drawing(clouds, config)
        return "\n".join(logs.output[1:])

    def test_nothing_to_say_about_letters_that_are_drawn_well(self) -> None:
        self.assertEqual(self.check("The café in España Ελλάδα Москва İstanbul"), "")

    def test_missing_letters_and_letters_that_must_be_joined(self) -> None:
        chinese = self.check("新闻 报道")
        self.assertIn("font_path", chinese)
        self.assertNotIn("raqm", chinese)
        for text in ("हिंदी समाचार", "أخبار اليوم", "חדשות היום", "ข่าววันนี้"):
            with self.subTest(text=text):
                self.assertIn("raqm", self.check(text))
                self.assertNotIn("raqm", self.check(text, raqm=True))

    def test_only_the_words_that_are_drawn_count(self) -> None:
        text = " ".join(f"{word} " * 2 for word in ("aa", "bb", "cc", "dd", "ee"))
        self.assertEqual(self.check(f"{text} 新闻", max_words=5), "")

    def test_own_fonts(self) -> None:
        from matplotlib import get_data_path

        font = Path(get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
        self.assertEqual(self.check("Հայերեն լուրեր", font_path=str(font)), "")
        with tempfile.TemporaryDirectory() as folder:
            contents = {"text.ttf": b"not a font", "cut.ttc": b"ttcf\0\1\0\0\0\0\0\1", "web.woff2": b"wOF2\0\1" + bytes(42), "empty.otf": b"OTTO" + bytes(20)}
            for name, content in contents.items():
                Path(folder, name).write_bytes(content)
            for path in (*(Path(folder, name) for name in contents), Path(folder), Path(folder, "missing.ttf")):
                with self.subTest(path=path), self.assertRaises(ConfigError) as error:
                    self.check("words", font_path=str(path))
                self.assertIn("font_path", str(error.exception))
            with self.assertRaises(ConfigError):  # also when there is nothing to draw
                config = WordcloudConfig(per_label=False, font_path=str(path))
                generate_wordclouds(pd.DataFrame({"content": [""]}), config, output_dir=folder)

    def test_no_words_need_no_library(self) -> None:
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(sys.modules, {"wordcloud": None}):
            self.assertEqual(generate_wordclouds(pd.DataFrame({"content": [""], "label": ["a"]}), WordcloudConfig(), output_dir=folder), [])

    def test_the_chosen_font_is_the_one_that_draws(self) -> None:
        from matplotlib import get_data_path

        data = pd.DataFrame({"content": ["some words to draw"]})
        images = []
        with tempfile.TemporaryDirectory() as folder:
            for font in (None, str(Path(get_data_path(), "fonts", "ttf", "DejaVuSerif.ttf"))):
                config = WordcloudConfig(per_label=False, width=120, height=100, font_path=font)
                images.append(generate_wordclouds(data, config, output_dir=folder)[0].sha256)
        self.assertNotEqual(*images)


if __name__ == "__main__":
    unittest.main()
