# Based on templates/report.html.j2
import uuid
from datetime import datetime
from pathlib import Path

import jinja2
from markupsafe import Markup


class ReportEngine(object):

    def __init__(self, title, template_path='templates/report.html.j2', output_path='reports/'):
        """Initialize the report engine.

        Parameters
        ----------
        title : str
            Report title.
        template_path : str
            Path to the Jinja2 HTML template.
        output_path : str
            Directory to save the rendered report.
        """
        self.title = title
        self.template_path = template_path
        self.date = datetime.today().strftime('%Y-%m-%d_%H-%M-%S')
        out_dir = Path(output_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.output_path = str(out_dir / f'report_{self.date}_{uuid.uuid4().hex[:6]}.html')
        self.labels = {}
        super().__init__()

    def add_label(self, name, hide_label_badge=True, collapsible=True, collapsed=False):
        """Adds a collapsible label section to the report.

        Parameters
        ----------
        name : str
            Label name (used as section identifier).
        hide_label_badge : bool
            Whether to hide the label badge in the template.
        collapsible : bool
            Whether the label section is collapsible.
        collapsed : bool
            Whether the label starts collapsed.
        """
        self.labels[name] = {
            'name': name,
            'collapsible': collapsible,
            'collapsed': collapsed,
            'hide_label_badge': hide_label_badge,
            'sections': [],
        }

    def add_section(self, label_name, title, collapsible=True, collapsed=False):
        """Adds a section under a label.

        Parameters
        ----------
        label_name : str
            Parent label name.
        title : str
            Section title.
        collapsible : bool
            Whether the section is collapsible.
        collapsed : bool
            Whether the section starts collapsed.
        """
        self.labels[label_name]['sections'].append({
            'title': title,
            'collapsible': collapsible,
            'collapsed': collapsed,
            'content': [],
        })

    # Item will be a dict
    def add_content(self, label_name, section_title, item):
        """Adds a content item to a section.

        Parameters
        ----------
        label_name : str
            Parent label name.
        section_title : str
            Target section title.
        item : dict
            Content item dict with 'type' and 'data' keys.
        """
        section = next(s for s in self.labels[label_name]['sections'] if s['title'] == section_title)
        section['content'].append(item)

    def add_image(self, label_name, section_title, data, mime='image/png', legend=None):
        """Adds a base64-encoded image to a section.

        Parameters
        ----------
        label_name : str
            Parent label name.
        section_title : str
            Target section title.
        data : str
            Base64-encoded image string.
        mime : str
            MIME type (default 'image/png').
        legend : str, optional
            Optional legend text below the image.
        """
        self.add_content(label_name, section_title, {
            'type': 'image',
            'data': data,
            'mime': mime,
            'legend': legend,
        })

    def add_html(self, label_name, section_title, data, use_iframe=False, height=600, title=None):
        """Adds raw HTML content to a section.

        Parameters
        ----------
        label_name : str
            Parent label name.
        section_title : str
            Target section title.
        data : str
            HTML string to embed.
        use_iframe : bool
            Whether to render in an iframe.
        height : int
            iframe height in pixels.
        title : str, optional
            Optional title for the iframe.
        """
        self.add_content(label_name, section_title, {
            'type': 'html',
            'data': Markup(data) if not use_iframe else data,
            'use_iframe': use_iframe,
            'height': height,
            'title': title,
        })

    def add_text(self, label_name, section_title, text):
        """Adds plain text content to a section.

        Parameters
        ----------
        label_name : str
            Parent label name.
        section_title : str
            Target section title.
        text : str
            Text content.
        """
        self.add_content(label_name, section_title, {'type': 'text', 'data': text})

    def add_table(self, label_name, section_title, columns, rows):
        """Adds a table to a section.

        Parameters
        ----------
        label_name : str
            Parent label name.
        section_title : str
            Target section title.
        columns : list[str]
            Column headers.
        rows : list[dict]
            Row data as list of dicts.
        """
        self.add_content(label_name, section_title, {'type': 'table', 'columns': columns, 'rows': rows})

    def add_df_as_table(self, label_name, section_title, df, max_rows=100, decimals=2):
        """Adds a pandas DataFrame as a table to a section.

        Parameters
        ----------
        label_name : str
            Parent label name.
        section_title : str
            Target section title.
        df : pd.DataFrame
            DataFrame to render.
        max_rows : int
            Maximum rows to include (default 100).
        decimals : int
            Decimal places for float rounding (default 2).
        """
        df = df.head(max_rows)
        df = df.map(lambda x: round(x, decimals) if isinstance(x, float) else x)
        columns = list(df.columns)
        rows = df.to_dict(orient='records')
        self.add_table(label_name, section_title, columns, rows)

    def render(self):
        """Renders the report to an HTML file using the Jinja2 template.

        Returns
        -------
        None
            Writes HTML file to output_path.
        """
        template_file = Path(self.template_path)
        search_root = template_file.parent if template_file.is_absolute() else Path(__file__).resolve().parents[3]
        template_name = template_file.name if template_file.is_absolute() else self.template_path
        env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(str(search_root)),
            autoescape=jinja2.select_autoescape(enabled_extensions=('html', 'htm', 'j2', 'xml')),
        )
        template = env.get_template(template_name)
        html = template.render(
            report_title=self.title,
            report_date=self.date,
            labels=list(self.labels.values()),
        )
        with open(self.output_path, 'w', encoding='utf-8') as f:
            f.write(html)