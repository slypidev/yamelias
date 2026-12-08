from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB, MultinomialNB, ComplementNB, BernoulliNB
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import SGDClassifier, Perceptron, PassiveAggressiveClassifier, LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

import copy


# EXTRA STEPS FUNCTIONS
def sparse_to_dense(X):
    """Converts a sparse matrix to a dense array.

    Parameters
    ----------
    X : scipy.sparse matrix
        Input sparse matrix.

    Returns
    -------
    np.ndarray
        Dense array.
    """
    return X.toarray()


# For models! Can also be used from vectorizer_dics if needed
EXTRA_STEPS = {
    "to_dense": FunctionTransformer(sparse_to_dense, accept_sparse=True),
}

random_state = 42

MODEL_MAP = {
    'KNeighborsClassifier': KNeighborsClassifier,
    'DecisionTreeClassifier': DecisionTreeClassifier,
    'SVC': SVC,
    'GaussianNB': GaussianNB,
    'MultinomialNB': MultinomialNB,
    'BernoulliNB': BernoulliNB,
    'ComplementNB': ComplementNB,
    'DummyClassifier': DummyClassifier,
    'SGDClassifier': SGDClassifier,
    'LinearSVC': LinearSVC,
    'Perceptron': Perceptron,
    'PassiveAggressiveClassifier': PassiveAggressiveClassifier,
    'MLPClassifier': MLPClassifier,
    'LogisticRegression': LogisticRegression,
    'XGBClassifier': XGBClassifier,
    'RandomForestClassifier': RandomForestClassifier,
    'AdaBoostClassifier': AdaBoostClassifier,
    'GradientBoostingClassifier': GradientBoostingClassifier,
    'LGBMClassifier': LGBMClassifier,
}

VECTORIZER_MAP = {
    'TfidfVectorizer': TfidfVectorizer,
}

# DEFAULT_MODEL_PARAMS = {'random_state': 42, 'n_jobs': -1}

MODEL_EXTRAS = { # some models require mandatory params
    'DecisionTreeClassifier': {'random_state': random_state},
    'SVC': {'random_state': random_state, 'probability': True},
    'LinearSVC': {'random_state': random_state},
    'Perceptron': {'random_state': random_state},
    'PassiveAggressiveClassifier': {'random_state': random_state},
    'MLPClassifier': {'random_state': random_state},
    'LogisticRegression': {'random_state': random_state, 'max_iter': 8000},
    'XGBClassifier': {'random_state': random_state, 'objective': 'binary:logistic', 'nthread': -1},
    'RandomForestClassifier': {'random_state': random_state},
    'AdaBoostClassifier': {'random_state': random_state},
    'GradientBoostingClassifier': {'random_state': random_state},
    'LGBMClassifier': {'random_state': random_state},
}


def __create_model(model_config):
    """Instantiates an sklearn classifier from a model configuration.

    Applies mandatory parameters (random_state, probability, etc.)
    from MODEL_EXTRAS.

    Parameters
    ----------
    model_config : dict
        Model configuration with 'class' key and 'parameters' dict.

    Returns
    -------
    sklearn.base.BaseEstimator
        Instantiated classifier.
    """
    cls = MODEL_MAP[model_config['class']]
    model = cls()
    # model.set_params(**DEFAULT_MODEL_PARAMS)
    if model_config['class'] in MODEL_EXTRAS:  # mandatory params on object creation
        model.set_params(**MODEL_EXTRAS[model_config['class']])
    return model


def __create_vectorizer(vec_name):
    """Instantiates a vectorizer from the VECTORIZER_MAP.

    Parameters
    ----------
    vec_name : str
        Vectorizer class name key (e.g. 'TfidfVectorizer').

    Returns
    -------
    sklearn.base.BaseEstimator
        Instantiated vectorizer.
    """
    vecto = VECTORIZER_MAP[vec_name]
    return vecto()


def build_pipelines(model_dic: dict, vectorizer_dic: dict) -> tuple[dict, dict]:
    """Builds sklearn Pipelines and parameter grids from YAML configs.

    For each vectorizer-model combination, creates a Pipeline with
    optional extra steps (e.g. to_dense for models needing dense input)
    and merges vectorizer and model parameter grids.

    Parameters
    ----------
    model_dic : dict
        Model configurations keyed by numeric ID.
    vectorizer_dic : dict
        Vectorizer configurations keyed by class name.

    Returns
    -------
    tuple[dict, dict]
        All pipelines and their corresponding parameter grids,
        keyed by "vectorizer__model_key".
    """
    all_pipelines = {}
    all_param_grids = {}

    for vec_name, vec_config in vectorizer_dic.items():
        for model_key, model_config in model_dic.items():

            # Skip incompatible combinations
            if model_key in vec_config["incompatible_models"]:
                continue

            key = f"{vec_name}__{model_key}"  # --> "tfidf__14", "bert__14"
            vecto = __create_vectorizer(vec_name)
            model = __create_model(model_config)
            # copy.deepcopy(vec_config["vectorizer"])
            steps = [(vec_name, vecto)]

            if model_key in vec_config["needs_dense"]:  # used from vectorizer_dic
                steps.append(("to_dense", copy.deepcopy(EXTRA_STEPS["to_dense"])))

            for step_name in model_config.get("pipeline_steps", []):  # used from models_dic
                if step_name not in dict(steps):  # avoid duplicate to_dense
                    steps.append((step_name, copy.deepcopy(EXTRA_STEPS[step_name])))

            steps.append(("clf", model))


            vec_config['parameters']['TfidfVectorizer__ngram_range'] = [tuple(x) for x in vec_config['parameters']['TfidfVectorizer__ngram_range']]


            all_pipelines[key] = Pipeline(steps)
            all_param_grids[key] = {
                **vec_config["parameters"],
                **model_config["parameters"]
            }

    return all_pipelines, all_param_grids
