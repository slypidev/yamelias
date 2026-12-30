"""The language filter: right answers, honours the YAML choice, and never needs the network."""

import importlib.util
import sys
import types
import unittest
from unittest import mock

import pandas as pd

from yamelias.core.config import DatasetCleaningConfig, DatasetEntryConfig, DatasetVariablesConfig
from yamelias.preprocessing import language
from yamelias.preprocessing.pipeline import preprocess_dataset, profile_dataset

HAS_FASTTEXT = importlib.util.find_spec("fast_langdetect") is not None


class TestLanguageFilter(unittest.TestCase):
    def setUp(self):
        language._get_detector.cache_clear()
        self.addCleanup(language._get_detector.cache_clear)

    @unittest.skipUnless(HAS_FASTTEXT, "fast-langdetect not installed")
    def test_default_detector_on_real_mistakes_of_the_old_one(self):
        self.assertEqual(DatasetCleaningConfig().language_detector, "fasttext")
        with mock.patch("socket.socket", side_effect=AssertionError("the filter must work offline")):
            # English texts that langdetect took for French, Catalan or Italian.
            for text in (
                "Cocaine cures COVID-19.",
                "UK's Covid-19 vaccine trial volunteer Dr Elisa Granato is dead.",
                "People violate social distancing protocol in a temple festival in Alappuzha India.",
                "BREAKING: NEW STUDY SHOWS MASKS REDUCE TRANSMISSION",
                "First line of an English report\nand its second line",
                "123",
            ):
                self.assertTrue(language.matches_language(text, "en"), text)
            for text in (
                "El gobierno anunció nuevas medidas económicas hoy.",
                "网传影片与新冠病毒疫情无关，此传言为错误讯息。",
                "Dal 3 maggio 2020 circola una presunta dichiarazione. " * 200,
                "El gobierno anunció nuevas \ud800 medidas económicas hoy.",  # broken character
            ):
                self.assertFalse(language.matches_language(text, "en"), text[:40])

    def test_yaml_choice_reaches_both_cleaning_styles(self):
        rows = pd.DataFrame({"content_text": ["some words to check here"], "label": ["real"]})
        for transforms in (None, ["filter_english_language"]):
            for choice in ("fasttext", "langdetect", "langid"):
                with self.subTest(transforms=transforms, choice=choice):
                    entry = DatasetEntryConfig(
                        file="mem.csv",
                        config=DatasetCleaningConfig(
                            language_detector=choice, transforms=transforms, remove_stopwords=False
                        ),
                        variables=DatasetVariablesConfig(title_column=None),
                    )
                    with mock.patch.object(language, "detect_language_code", return_value="es") as detect:
                        self.assertEqual(len(preprocess_dataset(rows, entry)), 0)
                    self.assertEqual(detect.call_args.kwargs["backend"], choice)

    def test_each_choice_runs_its_own_detector(self):
        fakes = {name: (lambda name=name: language.Detector(lambda _text: name, frozenset())) for name in language.DETECTOR_LOADERS}
        with mock.patch.dict(language.DETECTOR_LOADERS, fakes):
            for name in fakes:
                self.assertEqual(language.detect_language_code("any text", backend=name), name)

    def test_missing_or_broken_detector_warns_once_and_falls_back(self):
        def _broken_model():
            detector = mock.Mock()
            detector.detect.side_effect = RuntimeError("model file is broken")
            return types.SimpleNamespace(LangDetectConfig=mock.Mock(), LangDetector=lambda _config: detector)

        for name, module in {"missing": None, "broken": _broken_model()}.items():
            language._get_detector.cache_clear()
            with self.subTest(name), mock.patch.dict(sys.modules, {"fast_langdetect": module}):
                with self.assertLogs("yamelias.preprocessing.language", level="WARNING") as logs:
                    self.assertFalse(language.matches_language("El gobierno anunció nuevas medidas económicas hoy.", "en"))
                    self.assertFalse(language.matches_language("Il governo ha annunciato oggi nuove misure.", "en"))
                self.assertEqual(sum("instead of 'fasttext'" in line for line in logs.output), 1)

    def test_report_uses_the_chosen_detector(self):
        rows = pd.DataFrame({"text": ["some words to check here"], "label": ["real"]})
        with mock.patch("yamelias.preprocessing.pipeline.detect_language_code", return_value="en") as detect:
            profile_dataset(rows, text_column="text", label_column="label", detect_language=True, language_detector="langid")
        self.assertEqual(detect.call_args.kwargs["backend"], "langid")


if __name__ == "__main__":
    unittest.main()
