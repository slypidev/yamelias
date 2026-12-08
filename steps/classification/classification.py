import base64
from io import BytesIO
import pprint
import pandas as pd
import numpy as np
import copy
import time
import joblib
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.linear_model import LogisticRegression, SGDClassifier, Perceptron, PassiveAggressiveClassifier, Ridge, \
    LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, AdaBoostClassifier, \
    GradientBoostingClassifier
from sklearn.svm import SVC, LinearSVC, SVR
from sklearn.naive_bayes import GaussianNB, MultinomialNB, ComplementNB
from sklearn.naive_bayes import BernoulliNB
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline

from sklearn import metrics
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
import plotly.graph_objects as go
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    #HalvingGridSearchCV,
    #HalvingRandomSearchCV,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    GroupKFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    ShuffleSplit,
    StratifiedShuffleSplit,
    TimeSeriesSplit,
    LeaveOneOut,
    LeavePGroupsOut,
)

from utils.balance_dataset import balance_dataset as baldat
from utils.classification.build_pipeline import build_pipeline as bp
from utils.plots import plot_to_base64 as utilplots
from utils.templates.report_engine import report_engine as repeng


random_state = 42

SEARCH_MAP = {
    'grid':              GridSearchCV,
    'randomized':            RandomizedSearchCV,
    #'halving_grid':      HalvingGridSearchCV, # Experimental
    #'halving_random':    HalvingRandomSearchCV, # Experimental
}

CV_MAP = {
    'kfold':                  KFold,
    'stratified_kfold':       StratifiedKFold,
    'group_kfold':            GroupKFold,
    'repeated_kfold':         RepeatedKFold,
    'repeated_stratified':    RepeatedStratifiedKFold,
    'shuffle_split':          ShuffleSplit,
    'stratified_shuffle':     StratifiedShuffleSplit,
    'loo':                    LeaveOneOut,
}
cv_dic_example = {'method': 'stratified_kfold', 'parameters': {'n_splits': 6, 'shuffle': True}} # __create_cv

search_dic_example = {'method': 'randomized', 'parameters':{'scoring': 'f1_macro', 'verbose': 0}} # __create_search


def __balance_dataset(data, label_column, elements):
    """Wrapper around the balance_dataset utility.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset to balance.
    label_column : str
        Column used for stratified sampling.
    elements : int
        Target number of samples per label.

    Returns
    -------
    pd.DataFrame
        Balanced dataset with up to `elements` rows per label.
    """
    return baldat.balance_dataset(data, label_column=label_column, elements=elements, random_state=random_state)

def __build_pipeline(model_dic: dict, vectorizer_dic: dict) -> tuple[dict, dict]:
    """Delegates pipeline and param grid construction to build_pipeline module.

    Parameters
    ----------
    model_dic : dict
        Dictionary of model configurations keyed by numeric ID.
    vectorizer_dic : dict
        Dictionary of vectorizer configurations keyed by name.

    Returns
    -------
    tuple[dict, dict]
        All pipelines and their corresponding parameter grids.
    """
    return bp.build_pipelines(model_dic=model_dic, vectorizer_dic=vectorizer_dic)

# cv_dic_example
def __create_cv(cv_dic, random_state):
    """Instantiates a cross-validation splitter from the YAML cv config.

    Parameters
    ----------
    cv_dic : dict
        CV configuration with 'method' (str) and 'parameters' (dict).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    BaseCrossValidator
        Configured CV splitter (e.g. StratifiedKFold).
    """
    cv_dic['parameters'].setdefault('random_state', random_state)
    return CV_MAP[cv_dic['method']](**cv_dic['parameters'])

#search_dic_example
def __create_search(pipeline, param_grid, search_dic, cv):
    """Instantiates a hyperparameter search object from the YAML search config.

    Parameters
    ----------
    pipeline : Pipeline
        sklearn pipeline to optimize.
    param_grid : dict
        Parameter grid to search over.
    search_dic : dict
        Search configuration with 'method' (str) and 'parameters' (dict).
    cv : BaseCrossValidator
        Cross-validation splitter.

    Returns
    -------
    SelectedSearchCV
        Configured search object (RandomizedSearchCV or GridSearchCV).
    """
    search_cls = SEARCH_MAP[search_dic['method']]
    search_dic['parameters'].setdefault('return_train_score', True)
    search_dic['parameters'].setdefault('n_jobs', -1)
    return search_cls(pipeline, param_grid, cv=cv, **search_dic['parameters'])


def __prepare_train_and_test(data,token_column, label_column,test_size):
    """Splits data into train/test sets and encodes labels.

    Parameters
    ----------
    data : pd.DataFrame
        Balanced dataset with text and label columns.
    token_column : str
        Column containing the tokenized text.
    label_column : str
        Column containing the target labels.
    test_size : float
        Proportion of data to reserve for testing.

    Returns
    -------
    tuple
        x_train, x_test, y_train, y_test, LabelEncoder
    """
    x = data[token_column]
    y = data[label_column]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y) # some models might work with string but others do not, but all work with numbers.

    x_train, x_test, y_train, y_test = train_test_split(x, y_encoded, test_size=test_size, stratify=y, random_state=random_state)
    return x_train, x_test, y_train, y_test,le

def __train_and_test(model_dic,all_pipelines,all_param_grids,x_train, x_test, y_train, y_test, label_encoder,search_dic, cv_dic):
    """Trains all pipelines with hyperparameter search, evaluates, and collects results.

       Iterates over every pipeline, runs the configured search, fits the best
       estimator, computes metrics (accuracy, F1, confusion matrix), and stores
       misclassified samples for failure analysis.

       Parameters
       ----------
       model_dic : dict
           Model configurations keyed by numeric ID.
       all_pipelines : dict
           Pipeline objects keyed by "vectorizer__model_key".
       all_param_grids : dict
           Parameter grids keyed by pipeline key.
       x_train : pd.Series
           Training text data.
       x_test : pd.Series
           Testing text data.
       y_train : np.ndarray
           Encoded training labels.
       y_test : np.ndarray
           Encoded testing labels.
       label_encoder : LabelEncoder
           Fitted encoder for label conversion.
       search_dic : dict
           Search configuration.
       cv_dic : dict
           Cross-validation configuration.

       Returns
       -------
       tuple[pd.DataFrame, list]
           Results DataFrame and list of Plotly confusion matrix traces.
       """
    traces = []  # PLOTLY
    results = []

    labels_from_encoder = label_encoder.classes_.tolist()
    num_classes = len(label_encoder.classes_)
    labels_int = list(range(num_classes))
    y_test = np.array(y_test)

    cv = __create_cv(cv_dic, random_state)

    not_in_proba = ['SGDClassifier', 'LinearSVC', 'Perceptron', 'PassiveAggressiveClassifier']  # Option on DICT

    tqdm_bar = tqdm(all_pipelines.items(), desc="Training models", dynamic_ncols=True)

    for key, pipeline in tqdm_bar:
        vec_name, model_key = key.split("__")
        model_key           = int(model_key)
        name                = model_dic[model_key]["name"]
        parameters          = all_param_grids[key]

        tqdm_bar.set_description(f"Training ({vec_name} | {name})")

        print(f'{f"Training ({vec_name} | {name})"}')

        search = __create_search(pipeline, parameters, search_dic, cv)

        start_time = time.time()
        try:
            search.fit(x_train, y_train)
        except Exception as e:
            print(f"Skipping {key}: {e}")
            continue
        end_time = time.time()

        best_model           = search.best_estimator_
        trainscore           = best_model.score(x_train, y_train)
        testscore            = best_model.score(x_test, y_test)
        predictions_training = best_model.predict(x_train)
        predictions          = best_model.predict(x_test)


        clf_name = pipeline.named_steps['clf'].__class__.__name__
        try:
            if clf_name in not_in_proba:
                probs = best_model.decision_function(x_test)
            else:
                probs = best_model.predict_proba(x_test)
        except Exception:
            probs = np.full(len(y_test), np.nan)


        accuracy_score_training = metrics.accuracy_score(y_train, predictions_training)
        accuracy_score = metrics.accuracy_score(y_test, predictions)

        classification_report_training = metrics.classification_report(
            y_train, predictions_training,
            output_dict=True, target_names=labels_from_encoder
        )
        classification_report_test = metrics.classification_report(
            y_test, predictions,
            output_dict=True, target_names=labels_from_encoder
        )

        f1_score_training = classification_report_training['macro avg']['f1-score']
        f1_score          = classification_report_test['macro avg']['f1-score']

        cm = confusion_matrix(y_test, predictions, labels=labels_int)

        # print_results += (
        #     f'\n------ {vec_name} | {name} ---------\n'
        #     f'{sklearn.metrics.classification_report(y_test, predictions, target_names=labels_from_encoder)}'
        #     f'\n------ {vec_name} | {name} ---------\n'
        # )

        # Plotly heatmap trace
        trace = go.Heatmap(
            z=cm,
            x=[f"Predicted: {l}" for l in labels_from_encoder],
            y=[f"Real: {l}" for l in labels_from_encoder],
            colorscale='Blues',
            colorbar=dict(title='Count'),
            name=f"{vec_name} | {name}",
            visible=len(traces) == 0
        )
        traces.append(trace)

        # Misclassified
        misclassified_indices = np.where(y_test != predictions)[0]

        results.append({
            'key':                    key,
            'vectorizer':             vec_name,
            'name':                   name,
            'best_parameters':        search.best_params_,
            'trainscore':             trainscore,
            'testscore':              testscore,
            'accuracy_score':         accuracy_score,
            'f1_score':               f1_score,
            'f1_score_training':      f1_score_training,
            'true':                   y_test[misclassified_indices],
            'predicted':              predictions[misclassified_indices],
            'misclassified_indices':  misclassified_indices,
            'classification_report':  classification_report_test,
            'probs':                  probs,
            'exec_time_sec':          end_time - start_time,
            'model':                  best_model
        })

    return pd.DataFrame(results), traces

#PLOTS
def __plot_train_vs_test(model_results):
    """Plots the difference between test and training F1 scores per model.

    Positive bars indicate better test performance (possible underfitting),
    negative bars indicate overfitting. Threshold lines at -0.05, -0.12,
    and median highlight problematic models.

    Parameters
    ----------
    model_results : pd.DataFrame
        Results DataFrame from __train_and_test.

    Returns
    -------
    str
        Base64-encoded PNG image of the plot.
    """
    model_results['f1_score_diff'] = model_results['f1_score'] - model_results['f1_score_training']

    plt.figure(figsize=(10, 6))
    legend = ''
    bars = plt.bar(model_results['name'], model_results['f1_score_diff'], color='skyblue')

    for i, bar in enumerate(bars):
        if model_results['f1_score_diff'].iloc[i] < 0:
            bar.set_color('indianred')


        yval = bar.get_height()
        legend += f'{i}: {model_results['name'].iloc[i]} - {model_results['vectorizer'].iloc[i]}<br>'
        plt.text(bar.get_x() + bar.get_width() / 2, yval,
                 f'{i}:{model_results['f1_score'].iloc[i]:.2f} - {model_results['f1_score_training'].iloc[i]:.2f}  ',
                 ha='center', va='center', color='darkgreen', rotation=-78, fontsize=10, fontweight='bold')

    # Add horizontal line at -0.05 threshold
    plt.axhline(y=-0.05, color='black', linestyle='--', label='Threshold (-0.05)', alpha=0.5)
    plt.axhline(y=-0.12, color='red', linestyle='--', label='Threshold (-0.12)', alpha=0.35)
    plt.axhline(y=model_results['f1_score_diff'].median(), color='yellow', linestyle='--',
                label=f'Threshold (Median: {model_results['f1_score_diff'].median():.2f})', alpha=0.95)

    plt.xlabel('Model')
    plt.ylabel('Performance Difference (f1_score - f1_score_training)')
    plt.title('Training vs Test: Performance Gap', loc='right')


    plt.xticks([])

    plt.legend()

    plt.tight_layout()

    return utilplots.plot_to_base64(), legend

def __plot_f1_score_train_vs_test(model_results):
    """Plots F1 score (test) vs F1 score (training) as horizontal bars per model.

    Parameters
    ----------
    model_results : pd.DataFrame
        Results DataFrame from __train_and_test.

    Returns
    -------
    str
        Base64-encoded PNG image of the plot.
    """
    plt.figure(figsize=(10, 6))

    bar_width = 0.35

    indices = range(len(model_results))

    # Plot f1_score as horizontal bars
    plt.barh(indices, model_results['f1_score'], height=bar_width, color='skyblue', label='f1_score')

    # Plot f1_score_training as horizontal bars (slightly offset to avoid overlap)
    plt.barh([i + bar_width for i in indices], model_results['f1_score_training'], height=bar_width, color='lightgreen',
             label='f1_score_training')

    # Add model names inside the bars
    for i, row in model_results.iterrows():
        # Place model names for f1_score
        plt.text(row['f1_score'] + 0.01, i, f'{row['f1_score']:.2f}', va='center', ha='left', fontsize=9,
                 fontweight='bold')
        # Place model names for f1_score_training
        plt.text(row['f1_score_training'] + 0.01, i + bar_width, f'{row['f1_score_training']:.2f}', va='center',
                 ha='left',
                 fontsize=9, fontweight='bold')

    plt.xlabel('F1 Score')
    plt.title('F1 Score vs F1 Score Training for Different Models')

    # Customize y-axis ticks to display model names
    plt.yticks([i + bar_width / 2 for i in indices], model_results['name'])

    plt.legend()

    plt.tight_layout()

    return utilplots.plot_to_base64()

def __plot_confusion_matrix(model_results, traces, labels_from_encoder, num_classes):
    """Builds an interactive Plotly confusion matrix with dropdown per model.

     Parameters
     ----------
     model_results : pd.DataFrame
         Results DataFrame from __train_and_test.
     traces : list
         Plotly Heatmap traces for each model's confusion matrix.
     labels_from_encoder : list[str]
         Human-readable class names from LabelEncoder.
     num_classes : int
         Number of unique classes.

     Returns
     -------
     str
         HTML string of the interactive Plotly figure.
     """
    tick_text_x = [f"Predicted: {l}" for l in labels_from_encoder]
    tick_text_y = [f"Real: {l}" for l in labels_from_encoder]

    # Derive labels directly from results — no more pipelines[idx+1]
    trace_labels = [
        f"{row['vectorizer']} | {row['name']}"
        for _, row in model_results.iterrows()
    ]

    # Buttons
    buttons = [
        dict(
            args=[
                {"visible": [i == idx for i in range(len(traces))]},
                {"title": {
                    "text": f"Confusion Matrix — {trace_labels[idx]} (Dropdown: click and hold then move up/down to navigate)"}},
            ],
            label=trace_labels[idx],
            method="update"
        )
        for idx in range(len(traces))
    ]

    layout = go.Layout(
        updatemenus=[dict(
            type="dropdown",
            x=0,
            y=1.15,
            xanchor="left",
            yanchor="top",
            showactive=True,
            buttons=buttons
        )],
        title=f"Confusion Matrix — {trace_labels[0]} (Dropdown: click and hold then move up/down to navigate)",
        xaxis=dict(
            tickmode="array",
            tickvals=list(range(num_classes)),
            ticktext=tick_text_x
        ),
        yaxis=dict(
            tickmode="array",
            tickvals=list(range(num_classes)),
            ticktext=tick_text_y
        ),
        height=max(400, 120 * num_classes),
        autosize=True,
        margin=dict(l=40, r=40, t=80, b=40),
    )

    fig = go.Figure(data=traces, layout=layout)

    fig.add_annotation(dict(
        font=dict(color="black", size=14),
        x=0.5, y=-0.15,
        showarrow=False,
        text="Predicted value",
        xref="paper", yref="paper"
    ))

    fig.add_annotation(dict(
        font=dict(color="black", size=14),
        x=-0.35, y=0.5,
        showarrow=False,
        text="Real value",
        textangle=-90,
        xref="paper", yref="paper"
    ))

    fig.update_layout(margin=dict(t=100, l=200))
    fig['data'][0]['showscale'] = True

    fig['data'][0]['showscale'] = True

    return fig.to_html(full_html='False')

def __plot_execution_time_comparison(model_results):
    """Scatter plot of execution time vs F1 score per model.

    Median lines divide the plot into quadrants. Top-left is best
    (fast, high F1), bottom-right is worst (slow, low F1).

    Parameters
    ----------
    model_results : pd.DataFrame
        Results DataFrame from __train_and_test.

    Returns
    -------
    str
        HTML string of the interactive Plotly figure.
    """
    fig = px.scatter(model_results,
                     x='exec_time_sec',
                     y='f1_score',
                     color='name',  # Use model names for color
                     symbol='name',  # Different markers for each model
                     color_continuous_scale='Paired',  # Color palette
                     labels={'exec_time_sec': 'Execution Time (seconds)', 'f1_score': 'F1 Score'},
                     title='Execution Time vs. F1 Score for Different Models')

    # Add horizontal and vertical median lines
    fig.add_shape(type='line', x0=model_results['exec_time_sec'].median(), y0=0,
                  x1=model_results['exec_time_sec'].median(),
                  y1=1.05, line=dict(color='black', dash='dash'))
    fig.add_shape(type='line', x0=0, y0=model_results['f1_score'].median(),
                  x1=model_results['exec_time_sec'].max() + 10,
                  y1=model_results['f1_score'].median(),
                  line=dict(color='black', dash='dash'))

    # Add text annotations for quadrant labels
    fig.add_annotation(x=model_results['exec_time_sec'].min() + 0.0005 * (
            model_results['exec_time_sec'].max() - model_results['exec_time_sec'].min()),
                       y=model_results['f1_score'].max() - 0.05 * (
                               model_results['f1_score'].max() - model_results['f1_score'].min()),
                       text='Best -->', showarrow=False, font=dict(size=12, weight='bold', color='red'))
    fig.add_annotation(x=model_results['exec_time_sec'].max() - 0.05 * (
            model_results['exec_time_sec'].max() - model_results['exec_time_sec'].min()),
                       y=model_results['f1_score'].max() - 0.05 * (
                               model_results['f1_score'].max() - model_results['f1_score'].min()),
                       text='Good Enough', showarrow=False, font=dict(size=12, weight='bold', color='red'))
    fig.add_annotation(x=model_results['exec_time_sec'].min() + 0.05 * (
            model_results['exec_time_sec'].max() - model_results['exec_time_sec'].min()),
                       y=model_results['f1_score'].min() + 0.05 * (
                               model_results['f1_score'].max() - model_results['f1_score'].min()),
                       text='<-- Not Enough', showarrow=False, font=dict(size=12, weight='bold', color='red'))
    fig.add_annotation(x=model_results['exec_time_sec'].max() - 0.05 * (
            model_results['exec_time_sec'].max() - model_results['exec_time_sec'].min()),
                       y=model_results['f1_score'].min() + 0.05 * (
                               model_results['f1_score'].max() - model_results['f1_score'].min()),
                       text='Worst', showarrow=False, font=dict(size=12, weight='bold', color='red'))

    # Add text for median lines (explaining the lines)
    # fig.add_annotation(x=1.1, y=0, text='Best Match: X Lowest and Y Highest', showarrow=False, font=dict(size=12, color='red'))
    # fig.add_annotation(x=1.1, y=0, text='Lines are median of exec_time (vertical) and f1-score (horizontal)', showarrow=False, font=dict(size=7, color='red'))

    fig.update_layout(
        xaxis_title="Execution Time (seconds)",
        yaxis_title="F1 Score",
        legend_title="Model",
        autosize=True,
        hovermode='closest',  # Show tooltip on closest point
    )

    return fig.to_html(full_html='False')

def __fails_for_report(model_results, x_test, y_test, le):
    """Collects misclassified samples across all models for failure analysis.

        Builds a DataFrame of misclassified texts with their true labels and
        the model that failed, then generates bar plots of failures per
        algorithm and per text frequency.

        Parameters
        ----------
        model_results : pd.DataFrame
            Results DataFrame from __train_and_test.
        x_test : pd.Series
            Testing text data.
        y_test : np.ndarray
            Encoded testing labels.
        le : LabelEncoder
            Fitted encoder for inverse-transforming labels.

        Returns
        -------
        tuple
            fails_to_table, b64_fails_per_algo, txt_counts_fails_table, b64_fail_count
        """
    fails = pd.DataFrame()

    x_test_reset = x_test.reset_index(drop=True)
    y_test_reset = pd.Series(y_test).reset_index(drop=True)

    for index, row in model_results.iterrows():
        name = row['name']
        missclassified = row['misclassified_indices']

        if isinstance(missclassified, float) and np.isnan(missclassified):
            continue

        for miss in missclassified:
            new_row = pd.DataFrame({
                'Algorithm': [name],
                'Original label': [le.inverse_transform([y_test_reset.iloc[miss]])[0]],
                'Text': [x_test_reset.iloc[miss]]
            })
            fails = pd.concat([fails, new_row], ignore_index=True)

    # Table of fails
    fails_to_table = baldat.balance_dataset(fails,'Algorithm', 50, random_state)

    # Fails per Algo
    algo_counts = fails['Algorithm'].value_counts()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(algo_counts.index, algo_counts.values, color='coral', edgecolor='black')
    ax.set_title('Fails per Algorithm')
    ax.set_xlabel('Number of Fails')
    ax.set_ylabel('Algorithm')
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()

    b64_fails_per_algo = utilplots.plot_to_base64()

    # Text count fails
    count_fails = fails['Text'].value_counts()

    additional_column = fails[['Text', 'Original label']].drop_duplicates()

    txt_counts_fails_table = count_fails.to_frame().reset_index().rename(columns={'index': 'Text'})

    txt_counts_fails_table = txt_counts_fails_table.merge(additional_column, on='Text', how='left') # Option to save to json/csv/xls

    txt_counts_fails_table = txt_counts_fails_table.head(50)

    # Fail count
    fail_dist = count_fails.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(fail_dist.index, fail_dist.values, color='steelblue')
    ax.set_xlabel('Count of models that Failed')
    ax.set_ylabel('Times Failed')
    ax.set_title('Distribution of Model Failures per Text count')
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    plt.tight_layout()

    b64_fail_count = utilplots.plot_to_base64()

    return fails_to_table, b64_fails_per_algo, txt_counts_fails_table, b64_fail_count

# REPORT
def __build_report(results, traces,label_encoder,labels_from_encoder, num_classes, search_dic, cv_dic, test_size, elements,x_test,y_test, output_path, report_title):
    """Assembles and renders the final HTML classification report.

    Generates all plots (train vs test, F1, confusion matrix, execution
    time, failure analysis) and assembles them into a ReportEngine
    template.

    Parameters
    ----------
    results : pd.DataFrame
        Full results DataFrame from __train_and_test.
    traces : list
        Plotly confusion matrix traces.
    label_encoder : LabelEncoder
        Fitted encoder for label information.
    labels_from_encoder : list[str]
        Human-readable class names.
    num_classes : int
        Number of unique classes.
    search_dic : dict
        Search configuration for the options summary.
    cv_dic : dict
        CV configuration for the options summary.
    test_size : float
        Test split ratio used.
    elements : int
        Number of balanced samples used.
    x_test : pd.Series
        Testing text data for failure analysis.
    y_test : np.ndarray
        Encoded testing labels for failure analysis.
    output_path : str
        Directory to save the report.
    report_title : str
        Title for the report.

    Returns
    -------
    None
        Writes HTML report to output_path.
    """

    results_table = results[['name','vectorizer','best_parameters','trainscore','testscore','accuracy_score','trainscore','f1_score_training','f1_score','exec_time_sec']]
    b64_plot_train_vs_test, legend_plot_train_vs_test = __plot_train_vs_test(results)
    b64_plot_f1_score_train_vs_test = __plot_f1_score_train_vs_test(results)
    html_plot_confusion_matrix = __plot_confusion_matrix(results, traces, labels_from_encoder, num_classes)
    html_plot_execution_time_comparison = __plot_execution_time_comparison(results)
    fails_to_table, b64_fails_per_algo, txt_counts_fails_table, b64_fail_count = __fails_for_report(results, x_test, y_test, label_encoder)

    options_summary = f'''
    Search Algortithm: {'\n'.join(f"  {k}: {v}" for k, v in search_dic.items())} \n
    CV Used: {'\n'.join(f"  {k}: {v}" for k, v in cv_dic.items())} \n
    Test size: {test_size} \n
    Elements: {elements} \n
    Number of classes: {num_classes} \n

    '''
    report = repeng.ReportEngine(report_title, output_path=output_path)

    label_title = report_title
    report.add_label(label_title)


    report.add_section(label_title, title='Options summary')
    report.add_text(label_title, 'Options summary', options_summary)

    report.add_section(label_title, title='Table of Results')
    report.add_df_as_table(label_title, 'Table of Results', results_table)

    report.add_section(label_title, title='Train vs Test')
    report.add_image(label_title, section_title='Train vs Test', data=b64_plot_train_vs_test, legend=legend_plot_train_vs_test)

    report.add_section(label_title, title='F1 Score Train vs Test')
    report.add_image(label_title, section_title='F1 Score Train vs Test', data=b64_plot_f1_score_train_vs_test)

    report.add_section(label_title, title='Interactive Confusion Matrix')
    report.add_html(label_title, section_title='Interactive Confusion Matrix', data=html_plot_confusion_matrix)

    report.add_section(label_title, title='Execution Time Comparison')
    report.add_html(label_title, section_title='Execution Time Comparison', data=html_plot_execution_time_comparison)

    report.add_section(label_title, title='Fails Analysis')
    report.add_df_as_table(label_title, 'Fails Analysis', fails_to_table)
    report.add_df_as_table(label_title, 'Fails Analysis', txt_counts_fails_table)
    report.add_image(label_title, 'Fails Analysis',b64_fails_per_algo)
    report.add_image(label_title, 'Fails Analysis', b64_fail_count)

    report.render()

# Saving models
def __save_model_results(model_results, models_output_path):
    for i, row in model_results.iterrows():
        model_key = row['key']
        clf_name = row['name']
        joblib.dump(row['model'], f"{models_output_path}/{clf_name}_{model_key}.joblib")

    # Then saving model_results (without models, saved just before)
    model_results.drop(columns=['model']).to_csv(f"{models_output_path}/results.csv", index=False)

# Main step
def do_classification(data, label_column='label', elements=5000, test_size=0.2, model_dic=None, vectorizer_dic=None,search_dic=None, cv_dic=None, report_output_path='./classification_output/', report_title='Classification Report', models_output_path='./models',):
    """ This is the point of entry for classification.
    Balances dataset, builds the pipeline from data given, performs train-test split, hyperparameter search with cross search validation, training, evaluation and lastly generates a HTML report.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset containing the text and label columns.
    label_column : str
        Name of the column containing the target labels.
    elements : int
        Number of balanced samples to use.
    test_size : float
        Proportion of data to reserve for testing.
    model_dic : dict
        Dictionary of model configurations keyed by numeric ID.
    vectorizer_dic : dict
        Dictionary of vectorizer configurations keyed by name.
    search_dic : dict
        Search method and parameters (method + parameters sub-dict).
    cv_dic : dict
        Cross-validation strategy and parameters (method + parameters sub-dict).
    report_output_path : str
        Directory where the HTML report will be saved.
    report_title : str
        Title of the generated report.
    models_output_path: str
        Directory to save the models trained on the dataset.

    Returns
    -------
    None
        Results are written to the report_output_path directory. Models and results saved in the models_output_path.
    """
    token_column = 'corpus_token'

    data[token_column] = data["title"].fillna("") + " " + data["content"].fillna("") # If there are news. Tweets wont be affected

    data = __balance_dataset(data, label_column, elements)

    all_pipelines, all_param_grids = __build_pipeline(model_dic, vectorizer_dic)

    #print(f'{all_pipelines}')

    x_train, x_test, y_train, y_test, label_encoder = __prepare_train_and_test(data, token_column,label_column,test_size)

    results, plotly_traces = __train_and_test(model_dic, all_pipelines, all_param_grids, x_train, x_test, y_train, y_test, label_encoder, search_dic, cv_dic)

    labels_from_encoder = label_encoder.classes_.tolist()
    num_classes = len(label_encoder.classes_)
    labels_int = list(range(num_classes))

    __build_report(results, plotly_traces,label_encoder, labels_from_encoder, num_classes, search_dic, cv_dic,test_size,elements,x_test,y_test, report_output_path,report_title)

    __save_model_results(results, models_output_path)

