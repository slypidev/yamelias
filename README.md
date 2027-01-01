<p align="center">
  <img src="docs/assets/yamelias_icon_hydra.svg" alt="yamelias icon" width="136" />
</p>

<h1 align="center">yamelias</h1>

<p align="center">
  <strong>Leak-free NLP experiments, from one command or from YAML</strong><br/>
  Preprocessing · Topic Modeling (LDA &amp; NMF) · Classification (Optuna / Halving / Embeddings / Ensembles) · Deep Learning (MLP / TextCNN / BiLSTM / BiGRU) · LLM Fine-Tuning · RAG · Wordclouds · Standalone HTML Reports · Private Colab
</p>

> [!WARNING]
> **yamelias is in early development and needs more testing.** You may get errors, and commands or settings may still change. If something fails, please [open an issue](https://github.com/slypidev/yamelias/issues) with the command and the error. Known limits are in [LIMITS.md](LIMITS.md).

---

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="yamelias architecture: a single command, a pipeline or a workflow runs the same steps, which prepare a clean corpus, experiment on it and save results that later commands reuse, on this computer, other machines or Colab" width="100%" />
</p>

1. **Prepare:** datasets are cleaned, labelled and deduplicated once into a clean corpus.
2. **Experiment:** each step reads that corpus. Start it with [its own command](#using-one-step-on-its-own), as a stage of `pipeline.yml`, or as a job of a `jobs:` workflow, which can also use [your own steps](#extending-with-plugins).
3. **Reuse:** every run gets its own folder with its reports, models and a `manifest.json`, ready for later commands.

Everything runs on this computer by default. Workflow jobs can also go to [other machines or Colab](#running-jobs-on-several-machines).

---

## Three ways to use it

All three run the same steps with the same settings. Choose by what you need:

| You want to | Use | Start with |
| :--- | :--- | :--- |
| Do one thing, such as cleaning a file or training a classifier | **A step command** | [Only one step](#only-one-step) |
| Run the built-in stages in order over one corpus | **A pipeline** (`pipeline.yml`) | [A pipeline](#a-pipeline) |
| Compare variants, reuse finished jobs, or use several machines | **A workflow** (`jobs:`) | [A workflow](#a-workflow) |

You can begin with one command and move to YAML later: each step command saves a `settings.yml` with its options.

**More:** [step commands](#using-one-step-on-its-own) · [every setting](#annotated-yaml-configuration-reference) · [all commands](#cli-quick-reference) · [web page and editor](#watching-runs-in-the-browser) · [several machines](#running-jobs-on-several-machines) · [other languages](#texts-in-other-languages) · [plugins](#extending-with-plugins) · [limits](LIMITS.md)

---

## Quickstart

You need Python **3.12+**. No database or GPU is needed.

```bash
git clone https://github.com/slypidev/yamelias.git
cd yamelias
pip install -e ".[all]" -c requirements.txt    # -c installs the exact versions that were tested
python -m spacy download en_core_web_sm        # only for topic modeling in English
```

`all` has cleaning, topics, classifiers and word clouds. Add the rest only if you need it:

| Extra | Adds |
| :--- | :--- |
| `.[dl]` | Neural classifiers with PyTorch |
| `.[llm]` | Language model fine-tuning and prompt benchmarks |
| `.[rag]` | Search by meaning (word search needs no extra) |
| `.[optuna,embeddings]` | Optuna search and sentence embeddings for classifiers |

In the examples, `{dataset_you_provide}` is your own file, with its extension: CSV (`.csv`), Excel (`.xlsx`), JSON (`.json`) or Parquet (`.parquet`). It can have any column names: preprocessing always writes the columns `title`, `content` and `label`, which the other steps read. It only needs to know which of your columns is which:

| Your file has | Add to `yamelias-preprocess` |
| :--- | :--- |
| `title`, `content_text` and `label` | Nothing: these are the default names |
| Other names, such as `headline`, `review` and `stars` | `--set variables.title_column=headline --set variables.content_text_column=review --set variables.label_column=stars` |
| No title | `--set variables.title_column=null` |
| No labels | `--set prepare.constant_label=none`, which gives every row the same label. Classifiers need real ones |

### Only one step

```bash
yamelias-preprocess --input data/{dataset_you_provide} --output-dir out/clean
yamelias-classify --input out/clean/corpus.parquet --cleaned-with out/clean/settings.yml --output-dir out/models
yamelias predict --model out/models/TfidfVectorizer_lr.joblib --text "A new text"
```

There is one command for each step. All have `--describe` (every option), `--check` (find problems without running) and `--json` ([details](#using-one-step-on-its-own)).

### A pipeline

Copy [`pipeline_example.yml`](pipeline_example.yml) to `pipeline.yml`, and set your file, columns and labels in it.

```bash
yamelias validate pipeline.yml --check-files
yamelias run pipeline.yml
yamelias run pipeline.yml --only classification    # one stage, with the corpus already prepared
```

### A workflow

Save this as `workflow.yml`. Each job says which results it needs, so yamelias knows the order:

```yml
name: my-experiment

jobs:
  clean:
    step: preprocessing
    inputs:
      files: ["data/{dataset_you_provide}"]

  clouds:
    step: wordclouds
    inputs:
      data: {from: clean, output: corpus}

  models:
    step: classification
    inputs:
      data: {from: clean, output: corpus}
      cleaned_with: {from: clean, output: settings}
    with:                                          # without it, tries two fast classifiers
      models:
        logreg: {name: Logistic Regression, class: LogisticRegression, parameters: {clf__C: [0.5, 1, 2]}}
        svm: {name: SVM, class: LinearSVC, parameters: {clf__C: [0.1, 1]}}

  search:
    step: rag
    matrix: {retrieval.mode: [lexical, hybrid]}    # one job for each value
    inputs:
      data: {from: clean, output: corpus}
```

```bash
yamelias run workflow.yml --check    # what would run, and what is already done
yamelias run workflow.yml            # a second run reuses the jobs that did not change
yamelias status experiments/my-experiment    # the state of each job, and why one failed
yamelias serve workflow.yml          # watch it and edit it in the browser
```

### Let an agent write it, and watch it live

A coding agent, such as Claude Code or Gemini, can write the workflow while you follow it in the browser:

1. **Ask for it:** "Write a `workflow.yml` that cleans `data/{dataset_you_provide}` and compares two classifiers. Check it with `yamelias run workflow.yml --check`."
2. **Open it:** `yamelias serve workflow.yml` shows the diagram, so you can review it before anything runs.
3. **Run it:** press **Run**, or let the agent use `yamelias run workflow.yml`. Either way, the page shows each job live, with its logs, errors and reports.

Agents can list the options of each step with `--describe`, and read results and errors with `--json`. Skills that teach them how to use yamelias are planned. Until then, review what they write.

### Using the results

Pipelines and workflows save each run in its own folder under `experiments/`.

```bash
yamelias rag query --index <rag folder>/index --question "What did doctors say about the vaccine?"
yamelias-report merge <report1.html> <report2.html>
yamelias-report compare experiments/run_A experiments/run_B    # two runs of a pipeline
```

---

## Private Google Colab + Google Drive Workflow (Zero Local Disk Usage)

To run heavy Optuna, embedding, or multi-model searches on Google Colab **without storing models or reports locally**:

1. Set `colab.drive_root: MyDrive/yamelias` in your YAML.
2. Pack a redacted step bundle (config + Parquet snapshot + output-cleared `.ipynb`):
   ```bash
   yamelias colab pack pipeline.yml --stage classification --output-dir colab_bundle
   ```
3. Upload `colab_bundle/bundle_config.yml` and `colab_bundle/corpus_snapshot.parquet` to your Google Drive folder `MyDrive/yamelias/bundles/classification/` (or to Colab's `/content/`, which the notebook automatically copies into Drive before running).
4. Open `colab_bundle/run_classification_colab.ipynb` in Colab (or run it directly through your connected `colab-mcp` session). The notebook mounts Google Drive, clones this repository, runs `yamelias run --only classification`, and writes all `.joblib` models, `manifest.json`, wordclouds, and HTML/JSON reports straight to `/content/drive/MyDrive/yamelias/experiments/`.

> Clear cell outputs before saving notebooks to Google Drive. Never embed tokens in `colab.repo_url`.

---

## Annotated YAML Configuration Reference

A misspelled option stops the run and suggests the right name. To share values between sections with YAML anchors, put them in a section whose name starts with `x-`, as in Docker Compose.

Every configuration file is validated by Pydantic v2 (`yamelias validate`) before any stage executes. Literal plaintext passwords are rejected — always use `${ENV_VAR}` placeholders (see `.env.example`).

<details>
<summary><strong>Show every setting</strong></summary>

```yaml
# 1. Runtime & bounded CPU budgeting (prevents nested-thread oversubscription)
runtime:
  n_jobs: 2                      # Global worker cap (nested estimators force n_jobs=1)
  random_state: 42               # Deterministic seed across splits, CV, LDA/NMF, Optuna
  experiments_dir: experiments   # Root directory for run_<timestamp>_<uid>/ outputs
  parallel_stages: false         # Run topic_modeling & classification concurrently when n_jobs >= 2
  device: auto                   # auto | cpu | cuda
  benchmark: false               # true writes benchmark.json + HTML report (same as `run --benchmark`)

# 2. Explicit plugin allowlist (unlisted installed entry points are NEVER imported)
plugins:
  enabled: []                    # e.g. ["my_normalizer"] or ["pkg-name:my_normalizer"]
  disabled: []                   # Always wins over enabled
  required: []                   # Fail pre-flight if missing

# 3. Storage backend (SQLite default; Parquet or MySQL also supported)
storage:
  backend: sqlite                # sqlite | parquet | mysql
  path: experiments/yamelias_corpus.db
  table: corpus                  # Validated against strict SQL identifier allowlist
  write_mode: replace            # replace (idempotent default) | append
  chunk_size: 5000
  # MySQL fields (only used when backend: mysql; schema in src/yamelias/core/sql/schema_mysql.sql):
  # host: ${YAMELIAS_DB_HOST:-localhost}
  # port: 3306
  # name: ${YAMELIAS_DB_NAME:-yamelias_corpus}
  # user: ${YAMELIAS_DB_USER:-yamelias}
  # password: ${YAMELIAS_DB_PASSWORD}

# 4. Canonical labels (YAML anchors keep mappings DRY)
labels:
  Real: &real real
  Fake: &fake fake

# 5. Preprocessing (canonical cleaning order or explicit composable transforms)
preprocessing:
  enabled: true
  deduplicate_across_datasets: true  # Deduplicates AFTER cleaning via normalized SHA-256
  datasets:
    - file: data/news.csv            # CSV, Excel (.xlsx), JSON, or Parquet
      source_name: news_v1           # Populates 'source_dataset' for StratifiedGroupKFold
      config:
        language: en                 # Language of the texts (see "Texts in other languages")
        lowercase: true
        remove_stopwords: auto       # auto | true | false | [your, own, words]
        keep_negations: auto         # Saves 'not', 'no', 'nor'... from the stopword list. Same values
        filter_language: auto        # Drops texts in other languages. auto | true | false (old name: filter_english)
        language_detector: fasttext   # fasttext (fast, offline) | langdetect | langid
        preserve_emojis: true
        clean_n: true
        clean_t: true
        clean_links: true
        fix_contractions: auto       # don't -> do not. auto | true | false | {short: long}
        remove_whitespace: true
        custom_stopwords: false      # true adds variables.stopwords to the stopword list
        separate_hashtags_mentions: true
        strip_hashtags_mentions_from_text: false
        generate_report: false       # Opt-in sampled before/after profiler (thermal-safe)
        report_max_rows: 2000
        prepare_dataset: true
        # Optional explicit transform order (built-ins + allowlisted preprocessor plugins):
        # transforms: [strip_urls_and_emails, normalize_characters, lowercase, remove_stopwords, collapse_whitespace]
      variables:
        title_column: title
        content_text_column: content_text
        label_column: class
        date_column: published_at    # Optional timestamp column for temporal splits
        stopwords: []
      prepare:
        dropna: true                 # false keeps rows without a label or title (the label stays empty)
        drop_duplicates: true
        drop_cols: []
        unmapped_label_policy: error # error (fail loudly) | drop
        mapping_data:
          class:
            real_news: *real
            fake_news: *fake
        reduce_to_cols: [title, content_text, class]
        drop_duplicates_on_col: [title, content_text]

# 6. Topic Modeling (Gensim LDA or sklearn NMF)
topic_modeling:
  enabled: true
  engine: lda                        # lda | nmf
  elements: 5000
  title_column: title
  content_column: content
  label_column: label
  spacy_model: en_core_web_sm        # Use the model of your language, such as es_core_news_sm
  options:
    filter_dtm: false
    dtm_filter_no_below: 2
    dtm_filter_no_above: 0.5
    lda_model_rush: true
    lda_model_rush_topic_range: [2, 3, 4]
    nmf_max_features: 2000
    nmf_beta_loss: frobenius         # frobenius | kullback-leibler

# 7. Classification (leak-free splitting, search & CV)
classification:
  enabled: true
  title_column: title
  content_column: content
  label_column: label
  elements: 5000
  test_size: 0.2
  balance_scope: train_only          # train_only (realistic test metrics) | full_corpus
  split:
    strategy: stratified             # stratified | temporal (strict train_date < cutoff <= test_date)
    date_column: published_at
    cutoff_date: null                # Optional ISO date e.g. 2024-06-01 (when strategy: temporal)
    missing_date_policy: error       # error | drop
  search:
    method: randomized               # grid | randomized | halving_grid | halving_random | optuna
    parameters:
      scoring: f1_macro
      n_iter: 10
      verbose: 0
  cv:
    method: stratified_kfold         # stratified_kfold | kfold | repeated_stratified_kfold |
                                     # stratified_group_kfold | group_kfold | time_series_split | leave_one_out
    parameters:
      n_splits: 5
      shuffle: true
  models:
    logreg:
      name: Logistic Regression
      class: LogisticRegression      # Also: LinearSVC, CalibratedClassifierCV, RandomForestClassifier,
                                     # MultinomialNB, XGBClassifier, LGBMClassifier, etc.
      parameters:
        clf__C: [0.5, 1.0, 2.0]
        clf__max_iter: [200]
  vectorizers:
    TfidfVectorizer:                 # Also: CountVectorizer, HashingVectorizer, SentenceTransformerVectorizer
      parameters:
        TfidfVectorizer__max_features: [500, 1000]
        TfidfVectorizer__ngram_range: [[1, 1], [1, 2]]
      needs_dense: []
      incompatible_models: []
  ensembles:                         # Optional tournament that combines the trained models
    enabled: false
    k: 3                             # Models per preset
    presets: [top_k, first_mid_bottom] # top_k | mid_k | bottom_k | first_mid_bottom | all
    methods: [soft_voting, stacking] # hard_voting | soft_voting | stacking

# 8. LLM fine-tuning (needs the `llm` extra)
llm:
  enabled: false
  mode: encoder_classification       # encoder_classification | causal_lora | causal_qlora
  task: classification               # classification | instruction_sft (causal modes only)
  base_model: distilbert-base-uncased # HuggingFace model ID or local path
  content_column: content
  label_column: label                # Used by task: classification
  target_column: target              # Used by task: instruction_sft
  elements: 2000
  max_length: 256
  epochs: 2.0
  batch_size: 8
  learning_rate: 0.00002
  precision: auto                    # auto | fp16 | bf16 | fp32
  # preset: balanced                 # starter | balanced | low_vram | max_quality | long_text
  # update: {method: lora}           # full | freeze | lora | oft
  optimizer: adamw_torch             # adamw_torch | adamw_bnb_8bit | paged_adamw_8bit | sgd | adafactor
  lr_scheduler: linear               # linear | cosine | constant | constant_with_warmup | polynomial
  neftune_noise_alpha: null          # Noise in the embeddings while training, such as 5
  label_smoothing: 0.0
  gradient_checkpointing: false      # Less memory, more time
  use_liger_kernel: false            # Needs `pip install liger-kernel` and a GPU
  torch_compile: false               # Needs `triton` on a GPU, or a C++ compiler on a CPU
  early_stopping:
    enabled: false
    patience: 3                      # Epochs in a row without improving
    val_size: 0.1                    # Taken from the training rows, never from the test rows
  lora:                              # Used when update.method is lora
    r: 16
    alpha: 32
    dropout: 0.05
  prompt_benchmark:                  # Base-vs-tuned comparison (causal modes only)
    enabled: false
    prompts: []                      # At least one prompt is required when enabled
  hf_token_env: null                 # NAME of an env var such as HF_TOKEN, never the token itself

# 9. Neural text classifier trained from scratch (needs the `dl` extra)
deep_learning:
  enabled: false
  architecture: textcnn              # textcnn | bilstm | bigru | mlp
  # representation: embedding        # textcnn, bilstm and bigru: embedding. mlp: tfidf_svd (default) | sentence_transformer
  content_column: content
  label_column: label
  val_size: 0.15                     # Taken from the training rows, never from the test rows
  embedding_dim: 128
  max_seq_len: 256
  kernel_sizes: [3, 4, 5]            # textcnn
  hidden_dim: 128                    # bilstm and bigru
  pooling: max                       # bilstm and bigru: mean | max | last
  hidden_dims: [128]                 # Layers of the mlp, or of the classifier after the others
  dropout: 0.3
  optimizer: adamw                   # adamw | adam | sgd
  learning_rate: 0.001
  scheduler: none                    # none | cosine | linear | reduce_on_plateau
  batch_size: 32
  epochs: 20
  class_weight: none                 # none | balanced
  precision: auto                    # auto | fp32 | fp16 | bf16
  early_stopping:
    patience: 3
    monitor: val_loss                # val_loss | val_f1_macro

# 10. RAG (chunk, index, retrieve and answer over the corpus)
rag:
  enabled: false
  content_column: content
  chunking:
    strategy: words                  # words | sentences | characters
    chunk_size: 200
    chunk_overlap: 40                # Must be smaller than chunk_size
  embedding:
    backend: tfidf                   # tfidf | sentence_transformers
  vector_store:
    backend: numpy                   # numpy | faiss | chroma (last two need sentence_transformers; chroma also needs `pip install chromadb`)
  retrieval:
    mode: dense                      # dense | lexical (BM25) | hybrid
    top_k: 5
    reranker:
      enabled: false
  generator:
    backend: extractive              # extractive (no LLM) | hf_local | openai_compatible
  evaluation:
    enabled: true
    auto_sample_queries: 10          # Self-retrieval queries sampled from the corpus

# 11. Wordclouds (Unicode-safe PNGs saved to experiments/run_<id>/artifacts/wordclouds/)
wordclouds:
  enabled: false
  corpus_wide: true
  per_label: true
  max_words: 100
  width: 800
  height: 400
  background_color: white
  colormap: viridis
  font_path: null                    # A .ttf, .otf or .ttc file, for alphabets that the default font lacks

# 12. Private Colab bundle settings (used by `yamelias colab pack`)
colab:
  repo_url: https://github.com/slypidev/yamelias.git
  branch: main
  accelerator: gpu                   # cpu | gpu | tpu
  extras: [optuna, embeddings]
  drive_root: MyDrive/yamelias       # Optional Google Drive folder for zero-local-disk persistence
```

</details>

---

## CLI Quick Reference

| Command | Purpose |
| :--- | :--- |
| `yamelias validate <config.yml> [--check-files] [--json]` | Validate a pipeline or a `jobs:` workflow (including composite templates and allowlisted plugins) before execution. |
| `yamelias run <config.yml> [--only <stage>] [--check] [--resume <run>] [--no-cache] [--json]` | Run a pipeline or a `jobs:` workflow with Overwatch staging, `.cache/` reuse, and `--resume`. `--check` previews cache hits without running compute. |
| `yamelias status <run or workflow folder> [--json]` | Inspect workflow run status, job states, transfers, and errors from `events.jsonl`. |
| `yamelias serve [<workflow.yml>] [--check] [--json]` | Watch workflows and their runs in the browser, and start, cancel or resume them ([details](#watching-runs-in-the-browser)). |
| `yamelias step <name> --enable-plugin <sel> [--input slot=path] [--output-dir <dir>]` | Run an allowlisted custom `step` plugin standalone (`--describe`, `--check`, `--set`, `--json`). |
| `yamelias-preprocess --input <file> --output-dir <dir> [--set option=value]` | Clean and label files without a pipeline ([details](#using-one-step-on-its-own)). |
| `yamelias-topic --input <file> --output-dir <dir> [--set option=value]` | Find the topics of each label without a pipeline ([details](#using-one-step-on-its-own)). |
| `yamelias-classify --input <file> --output-dir <dir> [--set option=value]` | Train and compare text classifiers without a pipeline ([details](#using-one-step-on-its-own)). |
| `yamelias-llm --input <file> --output-dir <dir> [--set option=value]` | Fine-tune a language model without a pipeline ([details](#using-one-step-on-its-own)). |
| `yamelias-dl --input <file> --output-dir <dir> [--set option=value]` | Train a neural text classifier without a pipeline ([details](#using-one-step-on-its-own)). |
| `yamelias-rag --input <file> --output-dir <dir> [--set option=value]` | Build and test a searchable index without a pipeline ([details](#using-one-step-on-its-own)). |
| `yamelias-wordclouds --input <file> --output-dir <dir> [--set option=value]` | Draw the most used words of a file and of each label without a pipeline ([details](#using-one-step-on-its-own)). |
| `yamelias predict --model <m.joblib> (--text '...' \| --input <file>)` | SHA-256 verified inference with the training's columns, cleaning & plugins (`--text-column`, `--title-column` and `--no-clean` to change it). |
| `yamelias rag query --index <dir>/index --question '...'` | Retrieve context from a saved index and answer (`--mode dense\|lexical\|hybrid`, `--top-k`, `--json`). |
| `yamelias llm benchmark --base-model <id> [--adapter <dir>] (--prompt '...' \| --prompts <file>)` | Benchmark a base model, optionally against its LoRA/QLoRA adapter. |
| `yamelias benchmark [--output-dir <dir>]` | Quick hardware and NLP throughput probe of this machine. |
| `yamelias plugins list [--json]` | Inspect installed `yamelias.plugins` entry points safely without importing code. |
| `yamelias colab pack <config.yml> --stage <stage>` | Generate redacted config, Parquet snapshot, and nbformat v4.5 notebook for Colab / `colab-mcp`. |
| `yamelias colab import-results <run_dir> --job <job_id> --results <archive>` | Check the results of a workflow job that ran on Colab free, and add them to its run (`--json`). |
| `yamelias-report merge <r1.html> <r2.html> ...` *(or `yamelias merge-reports`)* | Merge standalone HTML reports into a sandboxed viewer (`sandbox="allow-scripts"`). |
| `yamelias-report compare <run_A> <run_B>` *(or `yamelias compare-runs`)* | Compare two runs (metric deltas, redacted config diff, input hashes) as HTML + JSON. |

---

### Watching runs in the browser

```bash
yamelias serve workflow.yml                    # its diagram and runs, with Run, Resume and Cancel
yamelias serve --experiments-dir experiments   # only the runs that already exist
yamelias serve workflow.yml --check --json     # check the settings without starting
```

It opens a page with the diagram of a `jobs:` workflow, the state of each job as it runs, transfers, logs, errors, the leaderboard and the HTML reports. Nothing else has to be installed. With a workflow file, the page can also [edit it](#editing-a-workflow-in-the-browser).

- **Signing in:** the command prints a link that signs you in. Programs can send `Authorization: Bearer <token>` to `/api/overview`, `/api/workflow` and `/api/runs/<workflow>/<run_id>`. Set your own token with `--token`.
- **Who can connect:** only this machine. `--host 0.0.0.0 --allow-lan` opens it to the network. Whoever has the token can then run your workflow, and traffic is not encrypted, so use it only on networks you trust.
- **Stopping:** Ctrl+C also cancels the runs started from the page. Continue them later with Resume. Runs started in a terminal are shown, but only that terminal can cancel them.
- **Resuming:** it uses the workflow given to the command, or the copy saved in the run when there is none. That copy does not work for workflows that use templates by a relative path: give the workflow file for those.

---

### Editing a workflow in the browser

Start the server with a workflow file and choose **Editor** at the top of the page:

```bash
yamelias serve workflow.yml
```

- **Diagram:** each job is a box, with its inputs on the left and its outputs on the right. Drag from an output to an input to connect them, or from `done` to `needs` to only fix the order. Wires with the wrong type, and cycles, are refused, and the bottom line says why. A `workflow:` job is a single box that opens to show the jobs inside. Its template is not edited there.
- **Settings:** choose a box to see a form with every setting of its step, its limits and its defaults. Only the settings that you change are written. `llm` jobs also show the presets.
- **YAML:** shows exactly what Save would write, and can be edited as text. While there is unsaved text, the diagram only shows it. A file with errors opens here, so that you can repair it.
- **Saving:** nothing is written until you press **Save**, and the workflow must be valid. Comments and the order of the file are kept. The places of the boxes are saved by themselves in `workflow.layout.json`, never in the YAML.
- **Conflicts:** if the file changes on disk meanwhile, for example because an agent edits it, the page says so and Save writes nothing. **Reload from disk** opens the new version and discards your unsaved changes.
- **Plugins:** `plugins:` is only shown. Edit that section in the file.

**Run** uses the file on disk, so save first. Nothing else has to be installed: the editor comes built in the package.

**Changing the editor itself** needs [Node.js](https://nodejs.org) 20 or newer. Its source is in `frontend/` (React and [React Flow](https://reactflow.dev)), and the two built files, `editor.js` and `editor.css` in `src/yamelias/cli/web_assets/`, are committed. A test fails if they do not match the source.

```bash
npm --prefix frontend ci
npm --prefix frontend run build   # or `run watch` while you work
npm --prefix frontend test
```

---

### Editing a workflow through the API

`yamelias serve workflow.yml` can also read, check and save that one file. These addresses need the token, like the others:

| Address | What it does |
| :--- | :--- |
| `GET /api/editor/catalog` | The steps, their ports, the JSON schema of their settings and the `llm` presets. |
| `GET /api/editor/workflow` | The YAML text, the same workflow as a graph, its errors, its `revision` and its layout. |
| `POST /api/editor/validate` | Checks `{graph}` or `{yaml_text}` and returns the resulting YAML. Writes nothing. |
| `POST /api/editor/save` | Saves `{base_revision, graph or yaml_text, layout?}`. |
| `POST /api/editor/layout` | Saves only `{layout}`: where each box is drawn, in `workflow.layout.json`. |

- **Your YAML stays yours:** saving a graph only rewrites what changed. Comments, blank lines, quotes and anchors elsewhere are kept (positions and new text come from `ruamel.yaml`).
- **No lost changes:** if the file changed since `base_revision`, for example because an agent edited it, the answer is `409` (`YAM-DAT-008`) and nothing is written.
- **Plugins:** the API never changes `plugins:` (`403`, `YAM-SEC-004`). Edit that section in the file.

### Running jobs on several machines

`runs_on:` in a `jobs:` workflow names a machine or a group of your private `inventory.yml`. Keep that file outside the repository.

```yaml
machines:
  desktop:   {kind: worker, groups: [gpu], allow_private: true, capabilities: {gpu: true, extras: [llm]}}
  notebook:  {kind: colab_free}
  colab_pro: {kind: colab_paid, colab_accelerator: T4}   # T4, L4, G4, A100 or H100
```

```bash
yamelias inventory check -i ~/inventory.yml
yamelias run workflow.yml -i ~/inventory.yml --limit desktop --check   # which machine runs each job
yamelias run workflow.yml -i ~/inventory.yml
```

Private data only goes to machines with `allow_private: true`. Colab can never be a `save:` target.

**Workers** run the jobs of `yamelias serve workflow.yml -i ~/inventory.yml`. They connect to the server and open no port.

```bash
yamelias worker pair-token --hub <url> --token <server token> --worker-id desktop   # on the server: a token that works once
yamelias worker pair --hub <url> --pairing-token <token> --name desktop             # on the other machine
yamelias worker start --hub <url> --token <worker token>
yamelias worker list --hub <url> --token <server token>                             # also: rename, revoke
```

**Colab free (`colab_free`)** does not allow automation, so you carry the files:

1. The run prepares `colab_bundle.tar.gz` in the folder of the job and ends as `awaiting_handover`, with exit code 1 because it is not complete. Jobs that do not need that result still run.
2. Extract `run_<job>_colab.ipynb` from the bundle, open it in Colab, choose **Run all**, and upload the bundle when asked. The bundle has the inputs, the code of yamelias and no tokens. Put tokens such as `HF_TOKEN` in Colab Secrets.
3. Import the `colab_results.tar.gz` that it gives you, and resume the run:

```bash
yamelias colab import-results experiments/<workflow>/runs/<run_id> --job <job_id> --results colab_results.tar.gz
yamelias run workflow.yml -i ~/inventory.yml --resume <run_id>
```

The job inspector of `yamelias serve` can also download the bundle and upload the results. Results that changed on the way, or that belong to an older attempt, are refused.

**Colab paid (`colab_paid`)** is automatic. It needs Linux, macOS or WSL, because `google-colab-cli` does not work on Windows.

- Install it with `pip install google-colab-cli`, and sign in once with `colab usage`.
- A job starts only if you have compute units left. The run records a cost warning, and what the GPU spends per hour.
- Each job gets its own runtime, which is closed at the end, also after errors, timeouts, cancellation or Ctrl+C. If closing cannot be confirmed, yamelias warns you: check `colab sessions`.
- `checkpoint-*` folders that a job writes are copied to `checkpoints/` in its folder every 5 minutes. The `llm` step only writes them, while it trains, with `early_stopping`.
- Tokens are not sent to Colab, so models that need one do not work there yet.
- Custom steps from plugins cannot run on Colab.

---

### Texts in other languages

English is the default. For another language, give its code; each part of the cleaning then uses what suits it:

```bash
yamelias-preprocess --input {dataset_you_provide} --set config.language=es --check   # shows what will be used
yamelias-preprocess --describe                                           # lists what each language has
```

| Value | Meaning |
|---|---|
| `auto` (default) | Use what the language has, and leave out what does not suit it. |
| `true` | Use it anyway. It warns when it is meant for another language, and stops when it cannot work. |
| `false` | Do not use it. |
| your own words | Use these instead. |

```yaml
config:
  language: es
  remove_stopwords: [el, la, de]              # a list
  keep_negations: ["no", ni, nunca]           # quotes: YAML reads no, yes, on and off as true or false
  fix_contractions: {pa: para, q: que}        # a map
  filter_language: auto                       # only auto, true or false
```

Any language works with your own words, even one that yamelias does not know. Each dataset has its own `language`. Topic modeling needs the spaCy model of the language: install it (`python -m spacy download es_core_news_sm`) and name it in `spacy_model`. The other steps split texts into words in any language that separates them with spaces. For word clouds in other alphabets, choose a font with `font_path`.

[LIMITS.md](LIMITS.md) lists what does not work well in some languages, and other things to keep in mind.

**To add support:**

- For a language: add its lines to `src/yamelias/core/languages.yml`. No code changes.
- For a new step: split texts with `src/yamelias/core/words.py`, and read what a language has with `src/yamelias/core/language.py`. A test catches the usual patterns that split words another way.

---

### Using one step on its own

Preprocessing, topic modeling, classification, LLM fine-tuning, deep learning, RAG and word clouds work without a pipeline YAML.

These commands share these flags: `--set option=value`, `--step-config settings.yml`, `--describe` (every option, with its type and default), `--check` (find problems, write no results) and `--json` (one JSON document on standard output, also for errors, with any `warnings`). The exit code is 0 when it worked and 1 when it failed. Each run saves `settings.yml` with the exact options used, which can be reused or pasted into a pipeline. Use one output folder for each step.

**Clean and label files**

```bash
yamelias-preprocess --input {dataset_you_provide} --check
yamelias-preprocess --input {dataset_you_provide} --output-dir out \
  --set variables.content_text_column=text --set config.lowercase=false
yamelias-preprocess --step-config out/settings.yml --input new.csv --output-dir out2
```

It writes `corpus.parquet`, or `corpus.csv` with `--format csv` (the format is not part of the saved settings). Set `config.generate_report=true` for an HTML report. Plugin transforms still need a pipeline.

**Find the topics of each label**

```bash
yamelias-topic --input out/corpus.parquet --output-dir topics
yamelias-topic --input {dataset_you_provide} --output-dir topics \
  --set content_column=text --set engine=nmf --set options.lda_model_rush_topic_range=[3,5,8]
yamelias-topic --step-config topics/settings.yml --input new.parquet --output-dir topics2
```

It writes `topics.json` (the words of each topic and the score of every number of topics tried) and an HTML report. The input needs a text column and a label column, and the text should be clean already. The saved settings do not include the input file.

**Train and compare classifiers**

```bash
yamelias-classify --input out/corpus.parquet --check
yamelias-classify --input out/corpus.parquet --cleaned-with out/settings.yml --output-dir models
yamelias-classify --input out/corpus.parquet --output-dir models2 \
  --set "models.svm={name: SVM, class: LinearSVC, parameters: {clf__C: [0.1, 1]}}"
yamelias predict --model models/TfidfVectorizer_lr.joblib --text "A new text"
```

It writes the trained models, `results.csv`, an HTML report, and the `manifest.json` that `yamelias predict` needs. Without `models` or `vectorizers` of your own it tries Logistic Regression and Naive Bayes on TF-IDF. With `--cleaned-with`, `yamelias predict` cleans new texts the same way as the training texts; without it, clean them yourself first. That file is not part of the saved settings.

**Fine-tune a language model** (needs `.[llm]`)

```bash
yamelias-llm --input out/corpus.parquet --output-dir tuned --check
yamelias-llm --input out/corpus.parquet --output-dir tuned
yamelias-llm --input qa.csv --output-dir tuned-qa --set task=instruction_sft \
  --set mode=causal_lora --set base_model=Qwen/Qwen2.5-0.5B-Instruct \
  --set content_column=question --set target_column=answer
```

It learns to classify texts, or to answer with `task=instruction_sft`. It writes the trained model in `adapter/`, `llm_metrics.csv` and an HTML report. The first run downloads the base model. Without a GPU, use a small model and few rows. An adapter cannot be trained further: start from its base model.

`llm.update` chooses which weights are trained:

| `update.method` | What it trains | Its options |
| :--- | :--- | :--- |
| `lora` (default) | A small adapter | `lora_variant`: `standard`, `dora`, `rslora` or `pissa`. The size is in `llm.lora`. |
| `oft` | A small adapter that only rotates the weights | `oft_block_size` or `oft_r`, `oft_eps`, `target_modules` |
| `freeze` | The last layers of the model | `unfreeze_last_n_layers` (2), `trainable_modules` such as `[lm_head]`. A classification head is always trained. |
| `full` | Every weight | |

- All of them work with `mode: encoder_classification` and `mode: causal_lora`. Despite its name, `causal_lora` only means a model that writes text, not in 4 bits. `causal_qlora` accepts only `lora`, without `pissa`.
- `full` and `freeze` save a whole model in `adapter/`, not an adapter. A `pissa` adapter is saved as an ordinary LoRA adapter with twice the rank.
- Without `update`, `lora.enabled` decides, as before: `lora` or `full`. With `full`, `freeze` or `oft`, `lora.enabled` is ignored and saved as `false`.

`llm.preset` fills a group of settings at once. What you write yourself always wins:

```bash
yamelias-llm --input out/corpus.parquet --output-dir tuned --set preset=low_vram --set epochs=4 --check
```

| Preset (version `2026-12`) | For |
| :--- | :--- |
| `starter` | A quick first run: 500 rows, 1 epoch |
| `balanced` | One ordinary GPU: 3 epochs, cosine schedule |
| `low_vram` | The least GPU memory: one row at a time, gradient checkpointing |
| `max_quality` | More rows and epochs, rsLoRA of rank 32, early stopping |
| `long_text` | Up to 2048 tokens. The base model must accept them: many encoders stop at 512 |

- The values are in [`llm_presets.py`](src/yamelias/core/llm_presets.py). Those made for LoRA, such as the learning rate, are not used with other methods.
- The report, `llm_meta.json` and the manifest of a job record the preset, its version and every final value. To keep a version when a newer one appears, set `preset_version`.
- `settings.yml` holds every value, so it repeats the run even if the preset changes later. For the same reason, changing `preset` there has no effect: start from your own YAML.

With `early_stopping.enabled`, part of the training rows decides when to stop, and the best epoch is kept. `--check` also finds missing libraries, such as `liger-kernel`, `bitsandbytes` or `triton`.

**Train a neural text classifier** (needs `.[dl]`)

```bash
yamelias-dl --input out/corpus.parquet --output-dir cnn --check
yamelias-dl --input out/corpus.parquet --cleaned-with out/settings.yml --output-dir cnn
yamelias-dl --input out/corpus.parquet --output-dir gru --set architecture=bigru \
  --set pooling=mean --set class_weight=balanced --set early_stopping.monitor=val_f1_macro
yamelias-dl --input out/corpus.parquet --output-dir mlp --set architecture=mlp --set hidden_dims=[256,64]
```

It trains one network from scratch: `textcnn`, `bilstm`, `bigru`, or `mlp` on TF-IDF. With `.[dl,embeddings]`, `mlp` can also read sentence embeddings (`--set representation=sentence_transformer`). It uses the GPU when there is one. It writes `checkpoint/`, `dl_metrics.csv`, `dl_meta.json`, `manifest.json` and an HTML report with the training curves. `--cleaned-with` only records in `manifest.json` how the texts were cleaned. `yamelias predict` does not read these models: open them from Python, with texts cleaned the same way.

```python
from yamelias.deep_learning import load_checkpoint

load_checkpoint("cnn/checkpoint").predict(["A new text"])
```

In a `jobs:` workflow, a matrix compares architectures. Each network ignores the options of the others:

```yaml
jobs:
  net:
    step: deep_learning
    matrix: {architecture: [mlp, textcnn, bilstm, bigru]}
    inputs:
      data: {from: clean, output: corpus}
    with: {epochs: 15, batch_size: 64}
```

**Build an index and ask it**

```bash
yamelias-rag --input out/corpus.parquet --output-dir search --set retrieval.mode=hybrid
yamelias rag query --index search/index --mode hybrid --question "What did doctors say about the vaccine?"
```

It writes the `index/` folder, the answers to the test questions in `rag_eval_results.csv` and an HTML report. Add your own questions with `evaluation.queries`; otherwise it tests itself with titles from the file. The default search compares words and needs no extra library. To search by meaning, install `.[rag]` and add `--set embedding.backend=sentence_transformers`. `yamelias rag query` answers with sentences from the texts, whatever `generator` the test used.

**Draw word clouds**

```bash
yamelias-wordclouds --input out/corpus.parquet --output-dir clouds --check
yamelias-wordclouds --input out/corpus.parquet --output-dir clouds --set max_words=50
```

It draws one PNG for the whole file and one for each label (`--set per_label=false` for files without labels), and an HTML report with all of them. It counts every word, so clean the texts first: otherwise words like "the" fill the clouds.

---

## Extending with Plugins

External packages expose plugins under a single entry-point group (`yamelias.plugins`) returning a `PluginSpec`:

```toml
# In your plugin package's pyproject.toml
[project.entry-points."yamelias.plugins"]
strip_accents = "my_pkg.transforms:register_strip_accents"
```

```python
from yamelias.core.plugins import PluginSpec

def register_strip_accents() -> PluginSpec:
    return PluginSpec(
        name="strip_accents",
        kind="preprocessor",
        factory=lambda text: text.replace("á", "a"),
        version="1.0.0",
    )
```

Enable it explicitly in YAML (`plugins.enabled: [strip_accents]`) and reference `"strip_accents"` in `config.transforms`.

Custom workflow steps use `kind="step"` and return a `StepDescriptor` with a `run_fn(ctx: StepRunContext) -> StepRunResult`:

```python
from pydantic import BaseModel, ConfigDict
from yamelias.core.plugins import PluginSpec
from yamelias.core.registry import PortSpec, StepDescriptor, StepRunContext, StepRunResult

class WordCountConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str = "content"

def run_word_count(ctx: StepRunContext) -> StepRunResult:
    out = ctx.job_dir / "counts.json"
    out.write_text('{"ok": true}\n', encoding="utf-8")
    return StepRunResult(outputs={"counts": out}, metrics={"ok": 1})

def register_word_count() -> PluginSpec:
    desc = StepDescriptor(
        name="word_count",
        config_section="word_count",
        config_model=WordCountConfig,
        extras=(),
        inputs=(PortSpec("data", "dataset"),),
        outputs=(PortSpec("counts", "json"),),
        run_fn=run_word_count,
    )
    return PluginSpec(name="word_count", kind="step", factory=lambda: desc, version="1.0.0")
```

Allow-list it under `plugins.enabled: [word_count]` in a `jobs:` workflow (including composite templates) or run it standalone with `yamelias step word_count --enable-plugin word_count --input data=corpus.parquet --output-dir out`.

---

## Security & Reproducibility Guarantees

- **No plaintext secrets**: literal `password` values in YAML fail pre-flight (`YAM-CFG-003`), and `manifest.json` / Colab bundles always use `redact_config`.
- **Single-read SHA-256 model integrity**: `yamelias predict` reads `.joblib` bytes once, checks SHA-256 against the trusted `manifest.json` before unpickling from memory (eliminating TOCTOU drift). *Never load a `.joblib` + `manifest.json` pair from an untrusted third party.*
- **Strict plugin allowlist**: `yamelias plugins list` and `PluginRegistry` never call `EntryPoint.load()` unless the plugin is explicitly allow-listed in `plugins.enabled`.
- **Closed web monitor**: `yamelias serve` listens only on this machine unless `--allow-lan` is given, needs a token, refuses requests from other sites, never edits files chosen by the browser (the editor API only writes the workflow given to the command and its `.layout.json`, and never its `plugins:`), and shows reports in a sandbox that cannot reach the server.
- **XSS-safe standalone reports**: Jinja2 `select_autoescape()` is enabled across all HTML templates, merged iframes run under `sandbox="allow-scripts"` (without `allow-same-origin`), and reports open without a server. Their text, numbers and tables work offline; the interactive charts (Plotly and pyLDAvis) load their scripts from the internet.

---

## Running Tests

The unit and integration tests take about half a minute and need no MySQL or GPU:

```bash
python -m unittest discover -s tests -v
```

Before changing code, read [AGENTS.md](AGENTS.md). To run lint, architecture and behaviour tests together (needs [uv](https://docs.astral.sh/uv/) and a `.venv` with `.[all]`), and to run them on every commit:

```bash
sh .githooks/pre-commit
git config core.hooksPath .githooks
```

### Updating libraries

[requirements.txt](requirements.txt) lists the exact versions that passed every test. To find out whether newer versions break anything, which library is the cause and which version still works:

```bash
uv run --no-project tools/check_updates.py            # core steps, about 3 minutes
uv run --no-project tools/check_updates.py --full     # also LLM, RAG and the end-to-end test
uv run --no-project tools/check_updates.py --accept   # --full, then save the new versions if they pass
```

It works in temporary environments that it deletes afterwards. Full logs stay in `experiments/updates/`.
