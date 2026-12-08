import os
import re
import sys
from datetime import datetime
from pathlib import Path
import yaml
import pandas as pd
from steps.preprocessing import preprocessing
from steps.topic_modeling import topic_modeling
from steps.classification import classification
from utils.input.read_file import read_file
from utils.database import database_manager as dbman

experiments_path = './experiments/'
_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def _expand_env_vars(value):
    """Recursively expands ``${VAR}`` and ``${VAR:-default}`` placeholders."""
    if isinstance(value, str):
        def _replace(match):
            var_name, default_value = match.group(1), match.group(2)
            env_value = os.environ.get(var_name)
            if env_value is not None and env_value != "":
                return env_value
            if default_value is not None:
                return default_value
            raise ValueError(
                f"Required environment variable '{var_name}' is not set."
            )

        return _ENV_VAR_PATTERN.sub(_replace, value)
    if isinstance(value, list):
        return [_expand_env_vars(item) for item in value]
    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}
    return value


# Separated from read_file for now
def get_yaml(yaml_path):
    """Loads and parses a YAML configuration file with env-var expansion.

    Parameters
    ----------
    yaml_path : str
        Path to the YAML file.

    Returns
    -------
    dict
        Parsed YAML configuration dictionary.
    """
    with open(yaml_path, encoding='utf-8') as f:
        yaml_cfg = yaml.safe_load(f)
    return _expand_env_vars(yaml_cfg)


def read_from_database(db_config):
    """Reads the full corpus table from the MySQL database.

    Parameters
    ----------
    db_config : dict
        Database configuration with keys: name, user, password, table,
        and optional host and port.

    Returns
    -------
    pd.DataFrame
        Dataset read from the database.
    """
    return dbman.database_read_table(
        db_config['name'],
        db_config['user'],
        db_config['password'],
        db_config['table'],
        db_host=db_config.get('host', 'localhost'),
        db_port=db_config.get('port', 3306),
    )


def save_to_database(dataset_to_save, db_config):
    """Inserts a DataFrame into the MySQL database table.

    Parameters
    ----------
    dataset_to_save : pd.DataFrame
        DataFrame to insert.
    db_config : dict
        Database configuration with keys: name, user, password, table,
        and optional host and port.

    Returns
    -------
    None
    """
    dbman.database_insert(
        dataset_to_save,
        db_config['name'],
        db_config['user'],
        db_config['password'],
        db_config['table'],
        db_host=db_config.get('host', 'localhost'),
        db_port=db_config.get('port', 3306),
    )


def prepare_dataset_for_database(df, config):
    """Renames columns to match the database schema and casts types.

    Renames title/content/label columns to fixed DB names, casts them
    to string, and drops the file-level 'id' column if present to avoid
    IntegrityError on insert.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed DataFrame.
    config : dict
        Variable config with 'title_column', 'content_text_column',
        'label_column'.

    Returns
    -------
    pd.DataFrame
        DataFrame ready for database insertion.
    """
    df.rename(columns={config['title_column']: 'title', config['content_text_column']: 'content',
                       config['label_column']: 'label'}, inplace=True)  # --> db names to variables
    if config['title_column']:
        df['title'] = df['title'].astype(str)
    df['content'] = df['content'].astype(str)
    df['label'] = df['label'].astype(str)
    if 'id' in df.columns:  # id of file != id of database
        df.drop(columns=['id'], inplace=True)
    return df


def step_preprocessing(yaml_cfg, report_output_path):
    """Runs the preprocessing stage for all datasets defined in the YAML.

    Reads each file, applies preprocessing, renames columns for the DB,
    concatenates all results, and inserts the full dataset into the
    database.

    Parameters
    ----------
    yaml_cfg : dict
        Full YAML configuration.

    Returns
    -------
    None
    """
    db = yaml_cfg['database']
    full_dataset = pd.DataFrame()

    for ds in yaml_cfg['preprocessing']['datasets']:
        print(f'Preprocessing {ds["file"]}')
        df = read_file(ds['file'])
        df = preprocessing.preprocess(df, config_dict=ds['config'], config_variables=ds['variables'], config_report=ds.get('report'), prep_config=ds.get('prepare'), report_output_path=report_output_path)
        df = prepare_dataset_for_database(df, ds['variables'])
        full_dataset = pd.concat([full_dataset, df], ignore_index=True)

    save_to_database(full_dataset, db)


def step_topic_modeling(yaml_cfg, report_output_path):
    """Runs the topic modeling stage.

    Reads the dataset from the database and passes it to the topic
    modeling pipeline with the configured options.

    Parameters
    ----------
    yaml_cfg : dict
        Full YAML configuration.
    report_output_path: str
        Path to the output report file.

    Returns
    -------
    None
    """
    db = yaml_cfg['database']
    data = read_from_database(db)

    topic_modeling.topic_modeling(data, yaml_cfg['topic_modeling']['options'],
                                  elements=yaml_cfg['topic_modeling']['elements'], report_output_path=report_output_path)


def step_classification(yaml_cfg, report_output_path,models_output_path):
    """Runs the classification stage.

    Reads the dataset from the database and passes it to the
    classification pipeline with all configured models, vectorizers,
    search, and CV parameters.

    Parameters
    ----------
    yaml_cfg : dict
        Full YAML configuration.

    report_output_path : str
        Path to the report output folder.

    models_output_path : str
        Path to the models output folder.

    Returns
    -------
    None
    """
    db = yaml_cfg['database']
    data = read_from_database(db)

    classification.do_classification(
        data,
        label_column=yaml_cfg['classification']['label_column'],
        elements=yaml_cfg['classification']['elements'],
        test_size=yaml_cfg['classification']['test_size'],
        model_dic=yaml_cfg['classification']['models'],
        vectorizer_dic=yaml_cfg['classification']['vectorizers'],
        search_dic=yaml_cfg['classification']['search'],
        cv_dic=yaml_cfg['classification']['cv'],
        report_output_path=report_output_path,
        models_output_path=models_output_path,
    )


def run_all_checks():
    """Runs all checking steps.
    Runs a series of checks to assure some requirements. Some might correct here other might need be corrected before starting again

    Parameters
    ----------

    Returns
    -------
    bool
        True if all checks pass, False otherwise.

    """
    print(f'Running all checks...\n')
    # Future use

    return True


def setup_experiments_dir(run_id, experiments_dir: Path) -> dict[str, Path]:
    """Sets up the experiments directory for all steps.
    Creates directories if they don't exist inside experiments directory for all steps, including subdirectories (reports, models...)

    Parameters
    ----------
    run_id : str
        Unique run ID.
    experiments_dir : pathlib.Path
        Path to the experiments directory.

    Returns
    -------
    dict [str, Path]
        Dict of the current experiment paths being name and path.
    """
    run_dir = experiments_dir / f'{run_id}'

    experiments_paths = {
        'run_id': run_dir,
        'preprocessing_base': run_dir / 'preprocessing',
        'topic_modeling_base': run_dir / 'topic_modeling',
        'classification_base': run_dir / 'classification',
    }
    experiments_paths['preprocessing_reports'] = experiments_paths['preprocessing_base'] / 'reports'
    experiments_paths['topic_modeling_reports'] = experiments_paths['topic_modeling_base'] / 'reports'
    experiments_paths['classification_reports'] = experiments_paths['classification_base'] / 'reports'
    experiments_paths['classification_models'] = experiments_paths['classification_base'] / 'models'

    for directory in experiments_paths.values():
        directory.mkdir(parents=True, exist_ok=True)

    return experiments_paths


def run_all_steps(yaml_cfg):
    """Orchestrates the full pipeline by running each stage if enabled.

    Checks the 'enabled' flag for preprocessing, topic modeling, and
    classification, and runs each stage sequentially.

    Parameters
    ----------
    yaml_cfg : dict
        Full YAML configuration.

    Returns
    -------
    None
    """
    # if not run_all_checks():
    #     sys.exit(1)

    # Setting up directory for current experiment
    experiments_dir = Path(experiments_path)
    experiments_dir.mkdir(exist_ok=True)

    current_run_id = f"run_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"

    paths_cfg = setup_experiments_dir(current_run_id, experiments_dir)

    preprocessing_output_path = f'{paths_cfg['preprocessing_reports']}/'

    topic_modeling_report_path = f'{paths_cfg['topic_modeling_reports']}/'

    classification_report_path = f'{paths_cfg['classification_reports']}/'
    classification_models_path = f'{paths_cfg['classification_models']}/'
    # Pipeline starts
    if yaml_cfg.get('preprocessing', {}).get('enabled'):
        step_preprocessing(yaml_cfg, preprocessing_output_path)

    if yaml_cfg.get('topic_modeling', {}).get('enabled'):
        step_topic_modeling(yaml_cfg, topic_modeling_report_path )

    if yaml_cfg.get('classification', {}).get('enabled'):
        step_classification(yaml_cfg, classification_report_path, classification_models_path)

    print(f'All steps completed. Dir is: experiments/{current_run_id}')


if __name__ == '__main__':
    if len(sys.argv) == 2:
        yaml_cfg_dict = get_yaml(sys.argv[1])
        run_all_steps(yaml_cfg_dict)
    else:
        print('Run python main.py <yaml config file>')



# Github

# Presentacion
# Documentación: