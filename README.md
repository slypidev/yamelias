<p align="center">
  <img src="docs/assets/yamelias_icon.jpg" alt="yamelias icon" width="140" />
</p>

<h1 align="center">yamelias</h1>

## Minimum requirements

`yamelias` requires Python 3.12+ and is designed to facilitate preprocessing, topic modeling, and classification model creation from text.

## Installation

Install `yamelias` and its dependencies from `pyproject.toml`:

```bash
pip install -e ".[all]"
python -m spacy download en_core_web_sm
```

Configure database credentials via environment variables (see `.env.example`) rather than placing passwords directly in YAML files.

## Usage
To use the program, fill in a YAML configuration file as follows:
```yaml
database: # Database settings. Schema is defined in src/yamelias/core/sql/schema_mysql.sql
  host: ${YAMELIAS_DB_HOST:-localhost}
  port: ${YAMELIAS_DB_PORT:-3306}
  name: ${YAMELIAS_DB_NAME:-yamelias_corpus}
  user: ${YAMELIAS_DB_USER:-yamelias}
  password: ${YAMELIAS_DB_PASSWORD}
  table: corpus

labels: # Common labels for all datasets. this way is cleaner
  Real: &real real
  Fake: &fake fake
  Satire: &satire satire

preprocessing:
  enabled: true
  datasets:
    - file: path to file goes hire
      config:
        lowercase: true
        remove_stopwords: true
        filter_english: true
        clean_n: true
        clean_t: true
        clean_links: true
        fix_contractions: true
        remove_whitespace: true
        custom_stopwords: false
        separate_hashtags_mentions: true
        generate_report: true # activates report:
        prepare_dataset: true # activates prepare:
      variables:
        title_column: title
        content_text_column: content_text
        label_column: class
        stopwords: []
      prepare:
        dropna: true
        drop_duplicates: true
        drop_cols: []
        mapping_data:
          class:
            'label_name': *fake
            'other_label_name': *real
        reduce_to_cols: [title, content_text, class]
        drop_duplicates_on_col: [title, content_text]
      report:
        unique_cols: ["class"] # Array of string names of columns

topic_modeling:
  enabled: true
  elements: 5000
  options:
    filter_dtm: false
    dtm_filter_no_below: 2
    dtm_filter_no_above: 0.5
    hdp_model: true
    lda_model: true
    lda_model_num_topics: 5
    lda_model_rush: true
    lda_model_rush_topic_range: [1,2,3]

classification:
  enabled: true
  label_column: label
  elements: 5000
  test_size: 0.2
  search:
    method: randomized
    parameters:
      scoring: f1_macro
      verbose: 0
  cv:
    method: stratified_kfold
    parameters:
      n_splits: 5
      shuffle: true
  models:
    1:
      name: KNeighbors Classifier
      class: KNeighborsClassifier
      parameters:
        clf__n_neighbors: [5, 7, 9, 12, 15, 22]
        clf__leaf_size: [5, 10, 20, 30, 40, 50]
        clf__weights: ["uniform", "distance"]
        clf__algorithm: ['auto', 'ball_tree', 'kd_tree', 'brute']
  vectorizers:
    TfidfVectorizer:
      parameters:
        TfidfVectorizer__max_features: [500, 1000, 1500]
        TfidfVectorizer__ngram_range: [[1, 1], [1, 2]]
      needs_dense: [4]
      incompatible_models: []
```
The database where the work will be done is required, along with the operations the user wants for preprocessing, topic modeling, or classification. Each step has an option to enable or disable it.

Then:
```bash
python main.py pipeline.yml
```

There is a report merger script. Usage:
```bash
python report_merger.py <path_to_report_1> ... <path_to_report_n>
```
