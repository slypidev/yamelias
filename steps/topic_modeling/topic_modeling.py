import base64
import re
from io import BytesIO
from datetime import datetime
import jinja2
from gensim.corpora import Dictionary
from gensim.models import HdpModel, CoherenceModel, LdaModel
from matplotlib import pyplot as plt
from wordcloud import WordCloud
import pyLDAvis.gensim_models


import pandas as pd

from utils.templates.report_engine.report_engine import ReportEngine
from utils.balance_dataset import balance_dataset as baldat
from utils.prepare_processed_data import prepare_processed_data_for_learning as prepdata

# Global variables
title_col_name = 'title'
content_col_name = 'content'
label_col_name = 'label'
random_state = 42

topic_modeling_options_default = {
    'filter_dtm': True,
    'dtm_filter_no_below': 2,
    'dtm_filter_no_above': 0.5,
    'hdp_model': True,
    'lda_model': True,
    'lda_model_num_topics': 5,
    'lda_model_rush': True,
    'lda_model_rush_topic_range': [],

}


def __lda_model_rush(corpus, doc_term_matrix, texts, topics_range):
    """Trains LDA models across a range of topic counts and selects the best.

      Iterates through each topic count, trains an LDA model, computes
      perplexity and coherence scores, and picks the model with the highest
      coherence and lowest perplexity. Generates a dual-axis plot, pyLDAvis
      interactive HTML, and a text summary of all scores.

      Parameters
      ----------
      corpus : list
          Bag-of-words corpus (list of term-frequency tuples per document).
      doc_term_matrix : gensim.corpora.Dictionary
          Dictionary mapping tokens to IDs.
      texts : pd.Series
          Tokenized text columns used for coherence computation.
      topics_range : list[int]
          List of topic counts to evaluate (capped to len(data)//3 upstream).

      Returns
      -------
      tuple[str, str, str]
          plot_base64 (base64-encoded perplexity/coherence chart),
          lda_rush_stats (text summary of per-topic scores and best model),
          lda_rush_html (interactive pyLDAvis HTML of the best model).
      """
    if len(topics_range) < 2:
        return None, None, None # Less topics could break pyLDAvis
    best_model = None
    best_coherence = 0
    best_perplexity = 0
    best_topic_num = topics_range[0]
    df_topics = pd.DataFrame({
        'num_topics': [],
        'perplexity': [],
        'coherence': [],
    })
    lda_rush_stats = 'Individual topic stats:\n'
    for num_topics in topics_range:
        lda = LdaModel(corpus=corpus, id2word=doc_term_matrix,
                       num_topics=num_topics, random_state=random_state,
                       chunksize=1000, passes=10, alpha='auto', decay=0.5, offset=64)

        perplexity = lda.log_perplexity(corpus)

        coherence_model_lda = CoherenceModel(model=lda, texts=texts, dictionary=doc_term_matrix,
                                             coherence='c_v')
        coherence_lda = coherence_model_lda.get_coherence()

        lda_rush_stats += f'\nPerplexity {num_topics}:  {perplexity} \nCoherence Score {num_topics}:{coherence_lda}\n'

        row = pd.DataFrame({
            'num_topics': [num_topics],
            'perplexity': [perplexity],
            'coherence': [coherence_lda]
        })
        df_topics = pd.concat([df_topics, row], ignore_index=True)

        if coherence_lda > best_coherence and perplexity < best_perplexity:
            best_model = lda
            best_topic_num = num_topics
            best_perplexity = perplexity
            best_coherence = coherence_lda

    lda_rush_stats += '\n\n Best topic stats:\n'
    lda_rush_stats += f'\n\n Best topics : {best_topic_num} \n Best Coherence Score: {best_coherence} \nBest Perplexity Score: {best_perplexity}'


    vis = pyLDAvis.gensim_models.prepare(best_model, corpus, doc_term_matrix)
    # pyLDAvis.save_html(vis, f"./topic_modeling_output/lda_reviews_rush_{best_topic_num}.html")
    lda_rush_html = pyLDAvis.prepared_data_to_html(vis)

    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:blue'
    ax1.set_xlabel('Number of Topics')
    ax1.set_ylabel('Perplexity', color=color)
    ax1.plot(df_topics['num_topics'], df_topics['perplexity'], label='Perplexity', marker='o', color=color)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.text(0.95, 1.01, 'The Lower The Better', fontsize=8, color=color, weight='bold', ha='center',
             transform=ax1.transAxes)

    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Coherence', color=color)
    ax2.plot(df_topics['num_topics'], df_topics['coherence'], label='Coherence', marker='s', color=color)
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.text(0.95, 1.05, 'The Higher The Better', fontsize=8, color=color, weight='bold', ha='center',
             transform=ax2.transAxes)

    plt.title('Perplexity and Coherence by Number of Topics')
    fig.legend(loc="upper right", bbox_to_anchor=(1, 1), bbox_transform=ax1.transAxes)

    plt.tight_layout()
    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plot_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    # lda_rush_stats_plot = f"""
    # <div class="section">
    #     <h2>LDA Model Rush Plot on {topics_range}</h2>
    #     <img src="data:image/png;base64,{plot_base64}">
    # </div>
    # """
    return plot_base64, lda_rush_stats, lda_rush_html


def __lda_model(corpus, doc_term_matrix, texts, num_topics):
    """Trains an LDA model with a fixed number of topics.

    Generates wordclouds per topic, computes perplexity and coherence,
    and produces an interactive pyLDAvis HTML visualization.

    Parameters
    ----------
    corpus : list
        Bag-of-words corpus.
    doc_term_matrix : gensim.corpora.Dictionary
        Dictionary mapping tokens to IDs.
    texts : pd.Series
        Tokenized text used for coherence computation.
    num_topics : int
        Fixed number of LDA topics to train.

    Returns
    -------
    tuple[str, str, str]
        wordclouds_html (inline HTML images of wordclouds per topic),
        lda_stats (text with perplexity and coherence scores),
        lda_html (interactive pyLDAvis HTML).
    """
    lda = LdaModel(corpus=corpus, id2word=doc_term_matrix,
                   num_topics=num_topics, random_state=random_state,
                   chunksize=1000, passes=10, alpha='auto', decay=0.5, offset=64)

    wordclouds_html = ''
    for i in range(0, num_topics):
        plt.figure()
        plt.imshow(WordCloud(background_color='white', prefer_horizontal=1.0)
                   .fit_words(dict(lda.show_topic(i, 20))))
        plt.axis("off")
        plt.title(f"Topic (no filter) #{i}")
        buf = BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        plot_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        wordclouds_html += f"""
            <h2>Topic {i}</h2>
            <img src="data:image/png;base64,{plot_base64}" alt="Image {i}">
        """

    coherence_model_lda = CoherenceModel(model=lda, texts=texts, dictionary=doc_term_matrix,
                                         coherence='c_v')
    coherence_lda = coherence_model_lda.get_coherence()

    lda_stats = f'\n Perplexity: {lda.log_perplexity(corpus)}\n \n Coherence Score: {coherence_lda} '


    vis = pyLDAvis.gensim_models.prepare(lda, corpus, doc_term_matrix)
    # pyLDAvis.save_html(vis, f"./topic_modeling_output/lda_reviews_{num_topics}.html")
    lda_html = pyLDAvis.prepared_data_to_html(vis)

    return wordclouds_html, lda_stats, lda_html


def __hdp_model(corpus, doc_term_matrix, texts):
    """Trains an HDP (Hierarchical Dirichlet Process) model.

    HDP automatically determines the number of topics. Returns a text
    summary with the number of discovered topics and the coherence score.

    Parameters
    ----------
    corpus : list
        Bag-of-words corpus.
    doc_term_matrix : gensim.corpora.Dictionary
        Dictionary mapping tokens to IDs.
    texts : pd.Series
        Tokenized text used for coherence computation.

    Returns
    -------
    str
        Text with discovered topic count and coherence score.
    """
    hdp_model = HdpModel(corpus=corpus, id2word=doc_term_matrix, random_state=random_state)

    coherence_model = CoherenceModel(model=hdp_model, texts=texts, dictionary=doc_term_matrix,
                                     coherence='c_v')
    coherence_score = coherence_model.get_coherence()

    results = f'Topics : {len(hdp_model.get_topics())} \n \n Coherence :: {coherence_score}'

    return results


def topic_modeling(data, topic_modeling_options, elements=None, report_output_path='./topic_modeling_output/', report_title='Topic Modeling Report'):
    """This is the point of entry for topic modeling.

       Groups the dataset by label, then for each label: tokenizes, lemmatizes,
       builds a document-term matrix, optionally filters extremes, creates a
       bag of words corpus, and runs HDP, LDA, and LDA-rush models. Results
       are assembled into an HTML report via ReportEngine.

       The LDA-rush topic range is automatically capped to len(subset)//3
       to prevent impossible fits on small labels.

       Parameters
       ----------
       data : pd.DataFrame
           Dataset with 'title', 'content', and 'label' columns.
       topic_modeling_options : dict
           Configuration dictionary with keys: filter_dtm, dtm_filter_no_below,
           dtm_filter_no_above, hdp_model, lda_model, lda_model_num_topics,
           lda_model_rush, lda_model_rush_topic_range.
       elements : int, optional
           Target balanced samples per label. If None, no balancing is applied.
       report_output_path : str
           Directory to save the HTML report.
       report_title : str
           Title for the generated report.

       Returns
       -------
       None
           Writes HTML report to report_output_path.
       """
    operations_options = {
        'bag_of_words': False,
        'lemmatize': True,
        'tokenizer': True,
        'tfidf_vectorizer': False,
    }
    default_msg = 'Not selected'

    hdp_model_results = lda_model_wordclouds = lda_model_results = lda_model_vis = lda_rush_stats_plot = lda_rush_stats = lda_rush_html = default_msg

    print(f'--- TOPIC MODELING STARTS ---\n')
    data.dropna(subset=['content'], inplace=True)
    if elements is not None:
        print(f'Balanced dataset for {elements} elements \n')
        data = baldat.balance_dataset(data, label_column='label', elements=elements, random_state=random_state)
    grouped = data.groupby('label')

    data_by_label = {label: group.reset_index(drop=True)
                     for label, group in grouped}
    labels_for_report = []

    report = ReportEngine(report_title, output_path=report_output_path)

    for label, data_subset in data_by_label.items():
        # Lemmatize
        print(f'{label}: Tokenizing and Lemmatizing\n')
        data_subset = prepdata.prepare_processed_data(data_subset, [title_col_name, content_col_name], operations_options)

        # dtm create: Dictionary (token_col)
        print(f'{label}: Creating doc term matrix\n')
        doc_term_matrix = Dictionary(data_subset[content_col_name])

        # dtm filter
        if topic_modeling_options['filter_dtm']:
            print(f'{label}: Applying filter to doc term matrix\n')
            doc_term_matrix.filter_extremes(no_below=topic_modeling_options['dtm_filter_no_below'],
                                            no_above=topic_modeling_options['dtm_filter_no_above'])

        # create corpus
        print(f'{label}: Creating corpus\n')
        corpus = [doc_term_matrix.doc2bow(text) for text in data_subset[content_col_name]]

        # hdp model
        # if topic_modeling_options['hdp_model']:
        #     print(f'{label}: Using HDP model\n')
        #     hdp_model_results = __hdp_model(corpus, doc_term_matrix, data_subset[content_col_name])

        # lda_model
        # if topic_modeling_options['lda_model']:
        #     print(f'{label}: Using LDA model with {topic_modeling_options['lda_model_num_topics']} topics \n')
        #     lda_model_wordclouds, lda_model_results, lda_model_vis = __lda_model(corpus, doc_term_matrix,
        #                                                                          data_subset[content_col_name],
        #                                                                          topic_modeling_options[
        #                                                                              'lda_model_num_topics'])

        # lda_model_topic_rush
        if topic_modeling_options['lda_model_rush']:
            rush_topic_range = topic_modeling_options['lda_model_rush_topic_range']
            max_topics = len(data_subset) // 3
            rush_topic_range = [t for t in rush_topic_range if t <= max_topics]
            if not rush_topic_range:
                rush_topic_range = [max(1, max_topics)]
            print(f'{label}: Doing LDA Model Rush with {rush_topic_range} topics \n')
            lda_rush_stats_plot, lda_rush_stats, lda_rush_html = __lda_model_rush(corpus, doc_term_matrix,
                                                                                   data_subset[content_col_name],
                                                                                   rush_topic_range)



        report.add_label(label, hide_label_badge=False)

        report.add_section(label, title='Perplexity and Coherence Chart')
        report.add_image(label, section_title='Perplexity and Coherence Chart', data=lda_rush_stats_plot)

        report.add_section(label,title='pyLDAvis explorer')
        report.add_html(label,section_title='pyLDAvis explorer', data=lda_rush_html)

    print(f'--- TOPIC MODELING ENDS ---\n')
    report.render()

    #     labels_for_report.append({
    #         "name": label,
    #         "collapsible": True,
    #         "collapsed": False,  # whether or not is the box open
    #         "sections": [
    #             {
    #                 "title": "Perplexity and Coherence Chart",
    #                 "collapsible": True,
    #                 "collapsed": False,
    #                 "content": [
    #                     {
    #                         "type": "image",
    #                         "data": lda_rush_stats_plot,
    #                         "mime": "image/png",
    #                         "legend": "LDA Model Rush Plot",
    #                     }
    #                 ],
    #             },
    #             {
    #                 "title": "pyLDAvis explorer",
    #                 "collapsible": True,
    #                 "collapsed": False,
    #                 "content": [
    #                     {
    #                         "type": "html",
    #                         "use_iframe": True,
    #                         "height": 700,
    #                         "data": lda_rush_html,
    #                     }
    #                 ],
    #             },
    #         ],
    #     })
    #
    #
    # data = {
    #         "report_title": "Topic Modelling Report",
    #         "report_date": datetime.today().strftime('%Y-%m-%d'),
    #         "labels": labels_for_report,
    #
    # }
    # # Load template jinja2
    # env = jinja2.Environment(loader=jinja2.FileSystemLoader("."))
    # template = env.get_template("/templates/report.html.j2")
    #
    #
    #
    # html_out = template.render(**data)
    #
    #
    # with open("./topic_modeling_output/topic_modeling_html_report_v2.html", "w", encoding="utf-8") as f:
    #     f.write(html_out)
    #
    # print("Report saved to ./topic_modeling_output/topic_modeling_html_report_v2.html")
    # # Jinja2!
    # html_content = f"""
    # <!DOCTYPE html>
    # <html>
    # <head>
    #     <title>Topic Model Report</title>
    #     <style>
    #         body {{
    #             font-family: Arial;
    #             margin: 0;
    #             padding: 0;
    #             display: flex;
    #             flex-direction: column;
    #             align-items: center;
    #             justify-content: center;
    #             min-height: 100vh;
    #             box-sizing: border-box;
    #         }}
    #         .section {{
    #             margin-bottom: 20px;
    #             width: 80%;
    #             text-align: center;
    #         }}
    #         img {{
    #             max-width: 100%;
    #             height: auto;
    #             display: block;
    #             margin: 0 auto;
    #         }}
    #         @page {{
    #             size: A4;
    #             margin: 1cm;
    #         }}
    #     </style>
    # </head>
    # <body>
    #     <h1>Topic Model Report</h1>
    #     <div class="section">
    #         <h2>HDP Model</h2>
    #         <p>{re.sub(r'\n', '<br>', hdp_model_results)}</p>
    #     </div>
    #     <div class="section">
    #         <h2>LDA Model {topic_modeling_options['lda_model_num_topics']} topics</h2>
    #         <h3> Perplexity and coherence </h3>
    #         <p>{re.sub(r'\n', '<br>', lda_model_results)}</p>
    #         <h3>Wordclouds</h3>
    #         {lda_model_wordclouds}
    #         <h3> Report of topics </h3>
    #         {lda_model_vis}
    #     </div>
    #     <div class="section">
    #         <h2>LDA Model Rush {topic_modeling_options['lda_model_rush_topic_range']}</h2>
    #         <h3> Perplexity and coherence per topic (TO REMOVE) </h3>
    #             <p>{re.sub(r'\n', '<br>', lda_rush_stats)}</p>
    #         <h3> A Plot of the previous </h3>
    #             <img src="data:image/png;base64,{lda_rush_stats_plot}">
    #         <h3> Best topic vis </h3>
    #             {lda_rush_html}
    #     </div>
    #     </div>
    # </body>
    # </html>
    # """
    # path_to_save = './topic_modeling_output/topic_modeling_html_report.html'
    #
    # with open(path_to_save, "w") as f:
    #     f.write(html_content)
    #
    # print(f'Report saved to {path_to_save}')


def check_topic_modeling_options():
    """
    Returns all options for topic modeling

       Returns
    -------
    dict
        Default configuration with keys: filter_dtm, dtm_filter_no_below,
        dtm_filter_no_above, hdp_model, lda_model, lda_model_num_topics,
        lda_model_rush, lda_model_rush_topic_range.

    """
    return topic_modeling_options_default
