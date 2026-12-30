"""Cleaning texts in any language: what is used, what is left out, and what the user is told."""

import importlib.util
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import yaml

from yamelias.core.config import DatasetEntryConfig, TopicModelingConfig
from yamelias.core.errors import ConfigError, StepExecutionError, YameliasError
from yamelias.core.language import (
    expand_contractions,
    get_language,
    known_languages,
    load_stopwords,
    parse_language,
)
from yamelias.core.nlp import ensure_nltk_resource, get_spacy_nlp
from yamelias.core.options import describe_options, validate_settings
from yamelias.preprocessing import language as detection
from yamelias.preprocessing import transforms as tx
from yamelias.preprocessing.pipeline import check_cleaning, preprocess_dataset
from yamelias.preprocessing.transforms import _stopword_set, clean_text_pipeline
from yamelias.topic.pipeline import _tokenize_documents


def installed(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


HAS_FASTTEXT = installed("fast_langdetect")
LISTS = {"en": {"the", "is", "not", "no"}, "es": {"el", "de", "no", "ni", "está"}, "de": {"ich", "im"}, "nl": {"het", "niet"}, "zh": {"的"}}


def fake_stopwords(code: str) -> frozenset[str]:
    if code not in LISTS:
        return load_stopwords(code)  # the real error
    return frozenset(LISTS[code])


def entry(config: str = "", **options) -> DatasetEntryConfig:
    """Build the settings from YAML text, as users write them."""
    options["config"] = yaml.safe_load(f"{{{config}}}")
    return validate_settings(DatasetEntryConfig, {"file": "mem.csv", **options}, origin="dataset")


class LanguageCase(unittest.TestCase):
    def setUp(self) -> None:
        patch = mock.patch("yamelias.preprocessing.transforms.load_stopwords", side_effect=fake_stopwords)
        patch.start()
        self.addCleanup(patch.stop)
        for cache in (_stopword_set, detection._get_detector, tx._warn_contractions_kept):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)

    def clean(self, text: str, config: str) -> str:
        return clean_text_pipeline(text, entry(config).config, detect_language=False)

    def plan(self, config: str, **options) -> tuple[dict, str]:
        """Return what the check says, and its warnings."""
        with self.assertLogs("yamelias", level="WARNING") as logs:
            detection._LOGGER.warning("so that there is always one")
            plan = check_cleaning(entry(config, **options))
        return plan, "\n".join(logs.output[1:])


class Cleaning(LanguageCase):
    def test_english_is_the_default_and_keeps_its_parts(self) -> None:
        self.assertEqual(clean_text_pipeline("The café isn’t OPEN!", entry().config, detect_language=False), "caf not open")

    def test_spanish_keeps_its_letters_and_loses_its_stopwords(self) -> None:
        text = "¡El niño NO está en la política, ni de broma! 🚀"
        self.assertEqual(self.clean(text, "language: es"), "niño no en la política ni broma 🚀")
        self.assertEqual(self.clean(text, "language: es, keep_negations: false"), "niño en la política broma 🚀")
        self.assertEqual(self.clean("El niño", "language: es, remove_stopwords: false"), "el niño")

    def test_own_words_replace_the_built_in_ones(self) -> None:
        self.assertEqual(self.clean("El PERRO corre", "language: es, remove_stopwords: [Perro]"), "el corre")
        self.assertEqual(self.clean("El perro no", "language: es, remove_stopwords: []"), "el perro no")
        own = "language: es, remove_stopwords: [de, 'no', ni], keep_negations: [ni]"
        self.assertEqual(self.clean("de no ni", own), "ni")

    def test_extra_stopwords_are_added_to_any_list(self) -> None:
        for config, expected in (("language: es", "perro"), ("language: sw", "el perro"), ("remove_stopwords: [perro]", "el")):
            with self.subTest(config=config):
                config = entry(f"{config}, custom_stopwords: true").config
                cleaned = clean_text_pipeline("el gato perro", config, extra_stopwords=["GATO"], detect_language=False)
                self.assertEqual(cleaned, expected)

    def test_contractions_of_other_languages_are_not_english(self) -> None:
        # The English library turns them into "i am haus" and "them casa".
        self.assertEqual(self.clean("im haus", "language: de, remove_stopwords: false"), "im haus")
        self.assertEqual(self.clean("em casa", "language: pt, remove_stopwords: false"), "em casa")

    def test_own_contractions(self) -> None:
        own = "language: es, remove_stopwords: false, fix_contractions: {Pa: para, pa que: para que, 'q': que}"
        self.assertEqual(self.clean("pa que veas, PA ti, papa, q tal", own), "para que veas para ti papa que tal")
        french = "language: fr, remove_stopwords: false, fix_contractions: {l': 'le ', aujourd’hui: ce jour}"
        self.assertEqual(self.clean("L’homme aujourd'hui, bel'le", french), "le homme ce jour bel'le")
        # In Hindi the vowel signs are part of the word.
        self.assertEqual(self.clean("क का", "language: hi, remove_stopwords: false, fix_contractions: {क: x}"), "x का")

    def test_the_same_accent_written_in_two_ways(self) -> None:
        for form in ("NFC", "NFD"):
            with self.subTest(form=form):
                text = unicodedata.normalize(form, "está el camión")
                self.assertEqual(self.clean(text, "language: es"), "camión")
                own = unicodedata.normalize(form, "camión")
                self.assertEqual(self.clean("el camión", f"language: es, remove_stopwords: [{own}]"), "el")

    def test_capitals_of_turkish(self) -> None:
        own = "language: tr, remove_stopwords: [için, ışık], fix_contractions: {bi: BİR}"
        self.assertEqual(self.clean("İÇİN IŞIK Bİ IRMAK", own), "bir ırmak")
        self.assertEqual(self.clean("İÇİN IRMAK", f"{own}, lowercase: false"), "IRMAK")

    def test_own_words_in_english_with_every_character_kept(self) -> None:
        text = unicodedata.normalize("NFD", "good café")
        for form in ("NFC", "NFD"):
            own = unicodedata.normalize(form, "filter_language: false, remove_stopwords: [café]")
            self.assertEqual(self.clean(text, own), "good")

    def test_own_contractions_respect_lowercase(self) -> None:
        own = "language: es, remove_stopwords: false, fix_contractions: {eeuu: Estados Unidos}"
        self.assertEqual(self.clean("En EEUU", own), "en estados unidos")
        self.assertEqual(self.clean("En EEUU", f"{own}, lowercase: false"), "En Estados Unidos")

    def test_own_contractions_are_the_same_in_a_list_of_transforms(self) -> None:
        own = "language: es, filter_language: false, remove_stopwords: false, fix_contractions: {pa: PARA}"
        for options, expected in (
            ("lowercase: true", "para casa"),
            ("transforms: [lowercase, fix_contractions]", "para casa"),
            ("transforms: [fix_contractions, lowercase]", "para casa"),
            ("lowercase: false", "PARA Casa"),
            # Only a list that names lowercase asks for it, whatever its option says.
            ("transforms: [fix_contractions]", "PARA Casa"),
            ("transforms: [lowercase, fix_contractions], lowercase: false", "para casa"),
        ):
            with self.subTest(options=options):
                self.assertEqual(self.clean("pa Casa", f"{own}, {options}"), expected)

    def test_own_contractions_with_any_apostrophe(self) -> None:
        for sign in "'\u2019\u2018\u02bc":
            for key in ("l'", "l\u2019"):
                with self.subTest(sign=ascii(sign), key=ascii(key)):
                    self.assertEqual(expand_contractions(f"L{sign}eau", {key: "le "}, "fr"), "le eau")
        # The apostrophes of other words stay as they were written.
        self.assertEqual(expand_contractions("d\u2019or l\u2019eau", {"l'": "le "}, "fr"), "d\u2019or le eau")

    def test_a_text_that_the_contractions_library_cannot_read_is_kept(self) -> None:
        # The library fails with this letter, because its lowercase is longer.
        text = "\u0130\u0130\u0130\u0130 can't"
        self.assertEqual(self.clean(text, "transforms: [fix_contractions]"), text)

    def test_scripts_stay_whole(self) -> None:
        for code, text in (("hi", "नमस्ते दुनिया"), ("th", "สวัสดี"), ("ar", "مُحَمَّد"), ("ru", "привет мир")):
            with self.subTest(code=code):
                self.assertEqual(self.clean(f"{text}!", f"language: {code}, remove_stopwords: false"), text)
        self.assertEqual(self.clean("a\u00adb 1️⃣ a_b", "language: hi, remove_stopwords: false"), "ab 1 a b")

    def test_any_language_works_with_its_own_parts_and_no_library(self) -> None:
        own = "language: xx, remove_stopwords: [lo], keep_negations: [na], fix_contractions: {i: ila}, filter_language: false"
        with mock.patch.dict("sys.modules", {"nltk": None, "contractions": None, "spacy": None}):
            self.assertEqual(self.clean("Lo i na Mundo", own), "ila na mundo")

    def test_hashtags_of_a_dataset(self) -> None:
        rows = pd.DataFrame({"content_text": ["hola #España #नमस्ते y adiós"], "label": ["a"]})
        for config, expected in (("language: es", "#España #नमस्ते"), ("filter_language: false", "#Espa")):
            result = preprocess_dataset(rows, entry(config, variables={"title_column": None}), detect_language=False)
            self.assertEqual(result["hashtags"].tolist(), [expected])
        self.assertEqual(self.clean("hola #España", "language: es, strip_hashtags_mentions_from_text: true"), "hola")

    def test_two_languages_do_not_mix(self) -> None:
        for _ in range(2):
            self.assertEqual(self.clean("the el", "language: es"), "the")
            self.assertEqual(self.clean("the el", ""), "el")

    def test_a_list_of_transforms_uses_the_language(self) -> None:
        steps = "transforms: [normalize_characters, fix_contractions, remove_stopwords]"
        self.assertEqual(self.clean("el niño", f"language: es, {steps}, fix_contractions: {{niño: chico}}"), "chico")
        # Naming a step asks for it, as before, even when its option is off.
        self.assertEqual(self.clean("the dog can't", f"{steps}, remove_stopwords: false"), "dog cannot")


class Filter(LanguageCase):
    TEXTS = (
        "El gobierno anunció nuevas medidas económicas para todo el país.",
        "The government announced new economic measures for the whole country.",
    )

    def kept(self, config: str) -> list[int]:
        rows = pd.DataFrame({"content_text": self.TEXTS, "label": ["es", "en"]})
        return preprocess_dataset(rows, entry(config, variables={"title_column": None}))["label"].tolist()

    @unittest.skipUnless(HAS_FASTTEXT, "fast-langdetect not installed")
    def test_keeps_the_chosen_language(self) -> None:
        for config, expected in (
            ("", ["en"]),
            ("language: es", ["es"]),
            ("language: es-MX, filter_language: true", ["es"]),
            ("language: es, filter_language: false", ["es", "en"]),
            ("language: es, transforms: [filter_language]", ["es"]),
            ("transforms: [filter_english_language], filter_language: false", ["en"]),
        ):
            with self.subTest(config=config):
                self.assertEqual(self.kept(config), expected)

    def test_a_language_that_the_detector_does_not_know(self) -> None:
        loader = {"fasttext": lambda: detection.Detector(lambda _text: "en", frozenset({"en"}))}
        with mock.patch.dict(detection.DETECTOR_LOADERS, loader):
            self.assertEqual(self.kept("language: xx"), ["es", "en"])
            plan, warnings = self.plan("language: xx")
            self.assertFalse(plan["other_languages_dropped"])
            self.assertIn("detector does not know xx", warnings)
            for asked in ("filter_language: true", "transforms: [filter_language]"):
                with self.subTest(asked=asked), self.assertRaisesRegex(ConfigError, "does not know xx"):
                    self.kept(f"language: xx, {asked}")

    def test_regions_do_not_matter(self) -> None:
        with mock.patch.object(detection, "detect_language_code", return_value="zh-cn"):
            self.assertTrue(detection.matches_language("网传影片与新冠", "zh"))

    def test_other_codes_of_a_language(self) -> None:
        for code in ("nb", "nn", "nn-NO"):
            self.assertEqual(parse_language(code), "no")
            with mock.patch.object(detection, "detect_language_code", return_value=code):
                self.assertTrue(detection.matches_language("Dette er ein tekst", "no"))

    def test_every_detector_lists_its_languages(self) -> None:
        for name, module in (("fasttext", "fast_langdetect"), ("langdetect", "langdetect"), ("langid", "langid")):
            if installed(module):
                with self.subTest(name=name):
                    self.assertLessEqual({"en", "es", "zh", "ar"}, detection.DETECTOR_LOADERS[name]().languages)

    def test_no_detector_keeps_every_row(self) -> None:
        broken = dict.fromkeys(detection.DETECTOR_LOADERS, mock.Mock(side_effect=ImportError))
        with mock.patch.dict(detection.DETECTOR_LOADERS, broken):
            self.assertEqual(self.kept("language: es, filter_language: true"), ["es", "en"])
            plan, warnings = self.plan("language: es")
        self.assertFalse(plan["other_languages_dropped"])
        self.assertNotIn("does not know", warnings)


class WhatTheUserIsTold(LanguageCase):
    def test_english_has_nothing_to_warn_about(self) -> None:
        loader = {"fasttext": lambda: detection.Detector(lambda _text: "en", frozenset({"en"}))}
        with mock.patch.dict(detection.DETECTOR_LOADERS, loader):
            plan, warnings = self.plan("")
        self.assertEqual(warnings, "")
        self.assertTrue(plan["other_languages_dropped"])
        self.assertEqual((plan["name"], plan["contractions"], plan["stopwords_removed"]), ("English", "English", 2))

    def test_a_missing_contractions_library_is_told(self) -> None:
        with mock.patch.dict("sys.modules", {"contractions": None}):
            plan, warnings = self.plan("filter_language: false")
            self.assertEqual(plan["contractions"], "none")
            self.assertEqual(warnings.count("'contractions' is not installed"), 1)
            self.assertIn("pip install", warnings)
            self.assertEqual(self.clean("they can't", "remove_stopwords: false"), "they can't")
            # Nothing to tell when it is not needed.
            tx._warn_contractions_kept.cache_clear()
            for config in ("fix_contractions: false", "language: es", "fix_contractions: {a: b}"):
                with self.subTest(config=config):
                    self.assertNotIn("not installed", self.plan(f"{config}, filter_language: false")[1])

    def test_a_missing_contractions_library_that_was_asked_for_is_an_error(self) -> None:
        with mock.patch.dict("sys.modules", {"contractions": None}):
            for asked in ("fix_contractions: true", "transforms: [fix_contractions]"):
                config = f"filter_language: false, remove_stopwords: false, {asked}"
                for run in (lambda: check_cleaning(entry(config)), lambda: self.clean("they can't", config)):  # noqa: B023
                    with self.subTest(asked=asked), self.assertRaises(StepExecutionError) as caught:
                        run()
                    self.assertEqual(caught.exception.code, "YAM-RUN-007")
                    self.assertIn("pip install contractions", caught.exception.hint)

    def test_parts_that_do_not_suit_the_language(self) -> None:
        for config, expected in (
            ("language: es, fix_contractions: true", "English contractions"),
            ("language: sw", "no stopword list that works for sw, so none are"),
            ("language: nl", "no list of negations for Dutch"),
            ("language: zh, remove_stopwords: true", "without spaces"),
            ("language: zh", "no stopword list that works for Chinese (zh), so none are"),
            ("language: es, remove_stopwords: [el, 'no']", "keeps these words of your stopword list: no"),
        ):
            with self.subTest(config=config):
                self.assertIn(expected, self.plan(f"{config}, filter_language: false")[1])

    def test_own_parts_do_not_warn(self) -> None:
        own = "language: sw, remove_stopwords: [na], fix_contractions: {a: b}, filter_language: false"
        plan, warnings = self.plan(own)
        self.assertEqual((warnings, plan["contractions"], plan["stopwords_removed"]), ("", "yours", 1))

    def test_negations_of_an_own_list_are_told(self) -> None:
        plan, _ = self.plan("language: es, remove_stopwords: ['no'], filter_language: false")
        self.assertIn("no", plan["negations_kept"])

    def test_negations_that_were_asked_for_and_are_missing(self) -> None:
        asked = "language: nl, keep_negations: true, filter_language: false"
        for remove in ("true", "auto", "[niet]"):
            with self.subTest(remove=remove), self.assertRaisesRegex(YameliasError, "no list of negations for Dutch"):
                check_cleaning(entry(f"{asked}, remove_stopwords: {remove}"))
        check_cleaning(entry(f"{asked}, remove_stopwords: false"))

    def test_a_missing_list_that_was_asked_for_is_an_error(self) -> None:
        for asked in ("remove_stopwords: true", "transforms: [remove_stopwords]"):
            with self.subTest(asked=asked), self.assertRaisesRegex(YameliasError, "no stopword list for sw"):
                check_cleaning(entry(f"language: sw, filter_language: false, {asked}"))

    def test_cleaning_that_leaves_nothing_is_noticed(self) -> None:
        rows = pd.DataFrame({"content_text": ["el", "de"], "label": ["a", "b"]})
        options = entry("language: es", variables={"title_column": None})
        with self.assertLogs("yamelias", level="WARNING") as logs:
            self.assertEqual(len(preprocess_dataset(rows, options, detect_language=False)), 0)
        self.assertIn("left no text in any of its 2 rows", logs.output[-1])


class Settings(unittest.TestCase):
    def test_language_codes(self) -> None:
        for written, code in (("es", "es"), ("pt-BR", "pt"), ("ZH_cn", "zh"), ("'no'", "no"), ("fil", "fil")):
            self.assertEqual(entry(f"language: {written}").config.language, code)
        for written, expected in (("no", "in quotes"), ("spanish", "Did you mean 'es'"), ("e", "two or three"), ("''", "two or three")):
            with self.subTest(written=written), self.assertRaisesRegex(ConfigError, expected):
                entry(f"language: {written}")

    def test_words_that_yaml_reads_as_something_else(self) -> None:
        for config in ("remove_stopwords: [no, el]", "keep_negations: [no]", "fix_contractions: {no: nada}", "fix_contractions: {n: no}"):
            with self.subTest(config=config), self.assertRaisesRegex(ConfigError, "in quotes"):
                entry(config)
        with self.assertRaisesRegex(ConfigError, "cannot be empty"):
            entry("fix_contractions: {'': x}")

    def test_wrong_values_say_what_is_valid(self) -> None:
        for option in ("remove_stopwords", "fix_contractions", "filter_language"):
            with self.subTest(option=option), self.assertRaisesRegex(ConfigError, "auto") as caught:
                entry(f"{option}: sometimes")
            self.assertTrue(caught.exception.origin.endswith(option))
            self.assertNotIn("also at", str(caught.exception))

    def test_the_old_name_still_loads(self) -> None:
        self.assertIs(entry("filter_english: false").config.filter_language, False)
        self.assertEqual(entry("remove_stopwords: 'true'").config.remove_stopwords, True)
        with self.assertRaisesRegex(ConfigError, "use only filter_language"):
            entry("filter_english: true, filter_language: true")

    def test_saved_settings_load_the_same(self) -> None:
        for config in ("", "language: 'no', remove_stopwords: ['no', el], fix_contractions: {q: que}, keep_negations: false"):
            settings = entry(config)
            saved = yaml.safe_load(yaml.safe_dump(settings.model_dump(mode="json"), allow_unicode=True))
            self.assertEqual(validate_settings(DatasetEntryConfig, saved), settings)

    def test_types_are_readable(self) -> None:
        types = {option["option"]: option["type"] for option in describe_options(DatasetEntryConfig)}
        self.assertEqual(types["config.remove_stopwords"], "auto | bool | list[str]")
        self.assertEqual(types["config.fix_contractions"], "auto | bool | dict[str, str]")
        self.assertEqual(types["config.filter_language"], "auto | bool")

    def test_the_language_file(self) -> None:
        for code, language in known_languages().items():
            with self.subTest(code=code):
                self.assertEqual(parse_language(code), code)
                self.assertTrue(all(isinstance(word, str) for word in language.negations))
        self.assertEqual(get_language("xx").name, "xx")

    @unittest.skipUnless(installed("nltk"), "nltk not installed")
    def test_every_stopword_list_exists(self) -> None:
        import nltk

        try:
            nltk.data.find("corpora/stopwords")
        except LookupError:
            self.skipTest("the stopword lists are not downloaded")
        for code, language in known_languages().items():
            if language.stopwords:
                with self.subTest(code=code):
                    self.assertGreater(len(load_stopwords(code)), 10)

    @unittest.skipUnless(installed("nltk"), "nltk not installed")
    def test_missing_stopwords_fails_after_unsuccessful_download(self) -> None:
        load_stopwords.cache_clear()
        self.addCleanup(load_stopwords.cache_clear)
        loaded_reader = mock.Mock(words=mock.Mock(return_value=["the"]))
        with (
            mock.patch("nltk.data.find", side_effect=LookupError),
            mock.patch("nltk.download", return_value=False),
            mock.patch("nltk.corpus.stopwords", loaded_reader),
        ):
            with self.assertRaises(LookupError):
                ensure_nltk_resource("corpora/stopwords", "stopwords")
            with self.assertRaises(YameliasError) as caught:
                load_stopwords("en")
        self.assertEqual(caught.exception.code, "YAM-DAT-009")

    def test_preprocess_check_reports_unreadable_file_before_missing_stopwords(self) -> None:
        import json

        from click.testing import CliRunner

        from yamelias.cli.preprocess import preprocess_cli

        load_stopwords.cache_clear()
        _stopword_set.cache_clear()
        self.addCleanup(load_stopwords.cache_clear)
        self.addCleanup(_stopword_set.cache_clear)
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch("nltk.data.find", side_effect=LookupError),
            mock.patch("nltk.download", return_value=False),
        ):
            bad = Path(folder, "bad.json")
            bad.write_text("{", encoding="utf-8")
            result = CliRunner().invoke(preprocess_cli, ["--input", str(bad), "--check", "--json"])
        self.assertEqual(result.exit_code, 1)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["error"]["code"], "YAM-DAT-001")


class TopicModel(unittest.TestCase):
    def setUp(self) -> None:
        get_spacy_nlp.cache_clear()
        self.addCleanup(get_spacy_nlp.cache_clear)

    def test_the_default_is_the_english_model(self) -> None:
        self.assertEqual(TopicModelingConfig().spacy_model, "en_core_web_sm")

    @unittest.skipUnless(installed("spacy"), "spacy not installed")
    def test_models_without_lemmas_or_a_token_pattern(self) -> None:
        import spacy

        # Spanish has no token pattern of its own, and a blank model gives no lemmas.
        with mock.patch("spacy.util.get_installed_models", return_value=["es_core_news_sm"]), mock.patch("spacy.load", return_value=spacy.blank("es")):
            tokens = _tokenize_documents(["El niño está en #España ex-ministro"], "es_core_news_sm")
        self.assertEqual(tokens, [["El", "niño", "está", "en", "#España", "ex-ministro"]])

    @unittest.skipUnless(installed("spacy"), "spacy not installed")
    def test_only_installed_models_are_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as folder, mock.patch("spacy.load") as load:
            for name in (folder, str(Path(folder) / "model"), "es_not_installed", "", "joblib", "yaml"):
                with self.subTest(name=name), self.assertRaises(YameliasError):
                    get_spacy_nlp(name)
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
