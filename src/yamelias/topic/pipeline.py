"""Modular LDA topic modeling with lazy NLP loading and corrected perplexity selection."""

from __future__ import annotations

import logging
import math
import os
import threading
from dataclasses import dataclass
from typing import Any

import pandas as pd

from yamelias.core.config import RuntimeConfig, TopicModelingConfig
from yamelias.core.errors import DataError, StepExecutionError
from yamelias.core.nlp import get_spacy_nlp
from yamelias.core.splitting import balance_corpus

_LOGGER = logging.getLogger(__name__)


@dataclass
class TopicLabelSummary:
    label: str
    best_num_topics: int
    best_coherence: float
    best_log_perplexity: float
    best_perplexity: float
    trials: list[dict[str, Any]]
    top_terms: list[tuple[int, str]]
    pyldavis_html: str | None = None
    engine: str = "lda"
    reconstruction_error: float | None = None
    warning_note: str | None = None
    skipped_reason: str | None = None


def select_best_lda_result(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the best LDA trial: highest coherence, breaking ties by higher log_perplexity.

    Gensim's ``log_perplexity`` is negative (closer to 0 means lower real perplexity
    ``exp(-log_perplexity)``), so ``max`` over ``(coherence, log_perplexity)`` is correct.
    """
    if not trials:
        raise StepExecutionError(
            code="YAM-RUN-001",
            origin="topic_modeling",
            cause="No LDA trials were produced to select from.",
        )
    return max(trials, key=lambda item: (_comparable(item["coherence"]), float(item["log_perplexity"])))


def _comparable(coherence: float) -> float:
    """Coherence is NaN when no two top words appear together: such a model is the worst, not the best."""
    return -math.inf if math.isnan(coherence) else float(coherence)


def _tokenize_documents(texts: list[str], model: str, *, use_spacy: bool = True) -> list[list[str]]:
    if not use_spacy:
        return [str(t).split() for t in texts if str(t).strip()]
    nlp = get_spacy_nlp(model)
    tokenized: list[list[str]] = []
    for doc in nlp.pipe(texts, batch_size=64):
        tokens = [
            tok.text if tok.text.startswith("#") else tok.lemma_ or tok.text  # not every model gives lemmas
            for tok in doc
            if not tok.is_space and tok.text.strip()
        ]
        if tokens:
            tokenized.append(tokens)
    return tokenized


def _skipped_summary(
    label: Any,
    engine: str,
    reason: str,
    warning_note: str | None = None,
) -> TopicLabelSummary:
    return TopicLabelSummary(
        label=str(label),
        best_num_topics=0,
        best_coherence=0.0,
        best_log_perplexity=0.0,
        best_perplexity=0.0,
        trials=[],
        top_terms=[],
        engine=engine,
        warning_note=warning_note,
        skipped_reason=reason,
    )


def _run_nmf_topic_modeling(
    balanced: pd.DataFrame,
    config: TopicModelingConfig,
    runtime: RuntimeConfig,
    topic_range: list[int],
    *,
    use_spacy: bool,
) -> list[TopicLabelSummary]:
    """Run sklearn NMF topic modeling per label, selecting K by coherence then reconstruction error."""
    from gensim import corpora
    from gensim.models import CoherenceModel
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import TfidfVectorizer

    summaries: list[TopicLabelSummary] = []
    for label_val, group in balanced.groupby(config.label_column, sort=True):
        texts = group[config.content_column].dropna().astype(str).tolist()
        tokenized = _tokenize_documents(texts, config.spacy_model, use_spacy=use_spacy)
        if not tokenized:
            reason = f"No usable tokens remained after tokenization ({len(texts)} raw docs)."
            _LOGGER.warning("Skipping NMF for label '%s': %s", label_val, reason)
            summaries.append(_skipped_summary(label_val, "nmf", reason))
            continue

        base_vec_kwargs: dict[str, Any] = {
            "max_features": config.options.nmf_max_features,
            "tokenizer": lambda doc: doc,
            "preprocessor": lambda doc: doc,
            "token_pattern": None,
            "lowercase": False,
        }
        vec_kwargs = dict(base_vec_kwargs)
        if config.options.filter_dtm:
            vec_kwargs["min_df"] = config.options.dtm_filter_no_below
            vec_kwargs["max_df"] = config.options.dtm_filter_no_above

        warning_note: str | None = None
        vectorizer = TfidfVectorizer(**vec_kwargs)
        try:
            tfidf_matrix = vectorizer.fit_transform(tokenized)
        except ValueError as exc:
            if config.options.filter_dtm:
                warning_note = (
                    f"filter_dtm(no_below={config.options.dtm_filter_no_below}, "
                    f"no_above={config.options.dtm_filter_no_above}) pruned all terms on "
                    f"{len(tokenized)} docs ({exc}); automatically fell back to unfiltered vocabulary."
                )
                _LOGGER.warning("NMF label '%s': %s", label_val, warning_note)
                vectorizer = TfidfVectorizer(**base_vec_kwargs)
                try:
                    tfidf_matrix = vectorizer.fit_transform(tokenized)
                except ValueError as fallback_exc:
                    reason = f"TF-IDF vectorization failed even without filter_dtm: {fallback_exc}"
                    _LOGGER.warning("Skipping NMF for label '%s': %s", label_val, reason)
                    summaries.append(_skipped_summary(label_val, "nmf", reason, warning_note=warning_note))
                    continue
            else:
                reason = f"TF-IDF vectorization failed: {exc}"
                _LOGGER.warning("Skipping NMF for label '%s': %s", label_val, reason)
                summaries.append(_skipped_summary(label_val, "nmf", reason))
                continue

        feature_names = vectorizer.get_feature_names_out()
        if len(feature_names) == 0:
            reason = "TF-IDF vocabulary is empty after tokenization."
            _LOGGER.warning("Skipping NMF for label '%s': %s", label_val, reason)
            summaries.append(_skipped_summary(label_val, "nmf", reason, warning_note=warning_note))
            continue

        dictionary = corpora.Dictionary(tokenized)
        solver = "mu" if config.options.nmf_beta_loss == "kullback-leibler" else "cd"
        trials: list[dict[str, Any]] = []
        top_terms_by_k: dict[int, list[tuple[int, str]]] = {}

        for k in topic_range:
            if k > min(tfidf_matrix.shape):
                continue
            nmf = NMF(
                n_components=k,
                random_state=runtime.random_state,
                init="nndsvda",
                solver=solver,
                beta_loss=config.options.nmf_beta_loss,
                max_iter=300,
            )
            nmf.fit(tfidf_matrix)
            err = float(nmf.reconstruction_err_)

            topic_word_lists: list[list[str]] = []
            formatted_terms: list[tuple[int, str]] = []
            n_top = min(8, len(feature_names))
            for t_idx, weights in enumerate(nmf.components_):
                top_idx = weights.argsort()[::-1][:n_top]
                words = [str(feature_names[i]) for i in top_idx if weights[i] > 0]
                if not words:
                    words = [str(feature_names[i]) for i in top_idx]
                topic_word_lists.append(words)
                expr = " + ".join(f"{weights[i]:.3f}*\"{feature_names[i]}\"" for i in top_idx)
                formatted_terms.append((t_idx, expr))

            try:
                coherence_model = CoherenceModel(
                    topics=topic_word_lists,
                    texts=tokenized,
                    dictionary=dictionary,
                    coherence="c_v",
                    processes=1,
                )
                coherence = float(coherence_model.get_coherence())
            except Exception as exc:
                _LOGGER.warning("NMF coherence computation failed for label '%s' (k=%d): %s", label_val, k, exc)
                coherence = 0.0

            trials.append(
                {
                    "num_topics": k,
                    "coherence": coherence,
                    "log_perplexity": -err,
                    "perplexity": err,
                    "reconstruction_error": err,
                }
            )
            top_terms_by_k[k] = formatted_terms

        if not trials:
            reason = (
                f"No topic counts in {topic_range} fit TF-IDF matrix shape "
                f"{tfidf_matrix.shape} (need K <= min(docs, terms))."
            )
            _LOGGER.warning("Skipping NMF for label '%s': %s", label_val, reason)
            summaries.append(_skipped_summary(label_val, "nmf", reason, warning_note=warning_note))
            continue
        best = max(
            trials,
            key=lambda item: (_comparable(item["coherence"]), -float(item["reconstruction_error"])),
        )
        best_k = int(best["num_topics"])
        summaries.append(
            TopicLabelSummary(
                label=str(label_val),
                best_num_topics=best_k,
                best_coherence=float(best["coherence"]),
                best_log_perplexity=float(best["log_perplexity"]),
                best_perplexity=float(best["perplexity"]),
                trials=trials,
                top_terms=top_terms_by_k[best_k],
                pyldavis_html=None,
                engine="nmf",
                reconstruction_error=float(best["reconstruction_error"]),
                warning_note=warning_note,
            )
        )
    return summaries


def check_tokenizer(model: str) -> None:
    """Split one sentence, so that a missing language model is found before a long run."""
    _tokenize_documents(["A short sentence."], model)


def select_documents(
    df: pd.DataFrame, config: TopicModelingConfig, random_state: int
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Check the settings against the data. Return the balanced documents to model, and the size of every label that is too small."""
    missing = [name for name in (config.content_column, config.label_column) if name not in df.columns]
    if missing:
        raise DataError(
            code="YAM-DAT-003",
            origin="topic_modeling",
            cause=f"Missing required column(s): {missing}.",
            hint=f"Available columns: {list(df.columns)}. Choose them with content_column and label_column.",
        )
    if len(config.options.lda_model_rush_topic_range) < 2:
        raise StepExecutionError(
            code="YAM-RUN-002",
            origin="topic_modeling.options.lda_model_rush_topic_range",
            cause="lda_model_rush_topic_range must include at least 2 topic counts.",
        )
    return balance_corpus(
        df,
        label_column=config.label_column,
        max_elements=config.elements,
        strategy=config.balance_strategy,
        min_class_samples=config.min_class_samples,
        random_state=random_state,
    )


def run_topic_modeling(
    df: pd.DataFrame,
    config: TopicModelingConfig,
    runtime: RuntimeConfig,
    *,
    use_spacy: bool = True,
    render_pyldavis: bool = True,
) -> list[TopicLabelSummary]:
    """Run Gensim LDA or sklearn NMF topic rush per label using configured columns."""
    balanced, dropped_classes = select_documents(df, config, runtime.random_state)
    topic_range = list(config.options.lda_model_rush_topic_range)
    dropped_summaries = [
        _skipped_summary(
            lbl,
            config.engine,
            f"Dropped before topic modeling ({cnt} docs < min_class_samples={config.min_class_samples}).",
        )
        for lbl, cnt in sorted(dropped_classes.items())
    ]

    if config.engine == "nmf":
        return _run_nmf_topic_modeling(
            balanced, config, runtime, topic_range, use_spacy=use_spacy
        ) + dropped_summaries

    from gensim import corpora
    from gensim.models import CoherenceModel, LdaModel, LdaMulticore

    use_multicore = (
        os.name != "nt"
        and runtime.n_jobs > 1
        and threading.current_thread() is threading.main_thread()
    )
    coherence_procs = min(runtime.n_jobs, 4) if use_multicore else 1

    summaries: list[TopicLabelSummary] = []
    for label_val, group in balanced.groupby(config.label_column, sort=True):
        texts = group[config.content_column].dropna().astype(str).tolist()
        tokenized = _tokenize_documents(texts, config.spacy_model, use_spacy=use_spacy)
        if not tokenized:
            reason = f"No usable tokens remained after tokenization ({len(texts)} raw docs)."
            _LOGGER.warning("Skipping LDA for label '%s': %s", label_val, reason)
            summaries.append(_skipped_summary(label_val, "lda", reason))
            continue

        warning_parts: list[str] = []
        dictionary = corpora.Dictionary(tokenized)
        if config.options.filter_dtm:
            dictionary.filter_extremes(
                no_below=config.options.dtm_filter_no_below,
                no_above=config.options.dtm_filter_no_above,
            )
            if len(dictionary) == 0:
                msg = (
                    f"filter_dtm(no_below={config.options.dtm_filter_no_below}, "
                    f"no_above={config.options.dtm_filter_no_above}) removed all tokens on "
                    f"{len(tokenized)} docs; automatically fell back to unfiltered vocabulary."
                )
                _LOGGER.warning("LDA label '%s': %s", label_val, msg)
                warning_parts.append(msg)
                dictionary = corpora.Dictionary(tokenized)

        corpus = [dictionary.doc2bow(doc) for doc in tokenized]
        if len(dictionary) == 0 or not any(corpus):
            reason = f"Vocabulary remained empty after tokenization ({len(tokenized)} docs)."
            _LOGGER.warning("Skipping LDA for label '%s': %s", label_val, reason)
            summaries.append(
                _skipped_summary(
                    label_val,
                    "lda",
                    reason,
                    warning_note=" ".join(warning_parts) if warning_parts else None,
                )
            )
            continue

        trials: list[dict[str, Any]] = []
        models_by_k: dict[int, LdaModel] = {}
        for k in topic_range:
            if use_multicore and len(corpus) >= 50:
                try:
                    lda = LdaMulticore(
                        corpus=corpus,
                        id2word=dictionary,
                        num_topics=k,
                        random_state=runtime.random_state,
                        passes=5,
                        workers=max(1, min(runtime.n_jobs, 4) - 1),
                    )
                except Exception:
                    lda = LdaModel(
                        corpus=corpus,
                        id2word=dictionary,
                        num_topics=k,
                        random_state=runtime.random_state,
                        passes=5,
                    )
            else:
                lda = LdaModel(
                    corpus=corpus,
                    id2word=dictionary,
                    num_topics=k,
                    random_state=runtime.random_state,
                    passes=5,
                )
            log_perp = float(lda.log_perplexity(corpus))
            coherence_model = CoherenceModel(
                model=lda,
                texts=tokenized,
                dictionary=dictionary,
                coherence="c_v",
                processes=coherence_procs,
            )
            coherence = float(coherence_model.get_coherence())
            trials.append(
                {
                    "num_topics": k,
                    "coherence": coherence,
                    "log_perplexity": log_perp,
                    "perplexity": float(2.0 ** (-log_perp)),
                }
            )
            models_by_k[k] = lda

        best = select_best_lda_result(trials)
        best_model = models_by_k[int(best["num_topics"])]

        vis_html: str | None = None
        if render_pyldavis:
            try:
                import pyLDAvis
                import pyLDAvis.gensim_models

                # n_jobs=1: the default (-1) resizes the joblib pool that the model search shares when
                # runtime.parallel_stages is true, and both stages then wait for each other forever.
                vis = pyLDAvis.gensim_models.prepare(
                    best_model, corpus, dictionary, mds="mmds", n_jobs=1
                )
                vis_html = pyLDAvis.prepared_data_to_html(vis)
            except Exception as exc:
                _LOGGER.warning("pyLDAvis preparation failed for label '%s': %s", label_val, exc)
                warning_parts.append(f"pyLDAvis visualization unavailable: {exc}")
                vis_html = None

        summaries.append(
            TopicLabelSummary(
                label=str(label_val),
                best_num_topics=int(best["num_topics"]),
                best_coherence=float(best["coherence"]),
                best_log_perplexity=float(best["log_perplexity"]),
                best_perplexity=float(best["perplexity"]),
                trials=trials,
                top_terms=best_model.print_topics(num_topics=-1, num_words=8),
                pyldavis_html=vis_html,
                warning_note=" ".join(warning_parts) if warning_parts else None,
            )
        )

    return summaries + dropped_summaries
