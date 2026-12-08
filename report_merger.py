from datetime import datetime
from pathlib import Path

import jinja2
import sys
from bs4 import BeautifulSoup




if __name__ == '__main__':
    if len(sys.argv) == 1:
        print(f'Each argument should be a path to a report.')
        sys.exit(1)
    template_path = 'templates/merged_report.html.j2'
    output_path = 'merged_reports/'
    merged_reports_save_dir = Path(output_path)
    merged_reports_save_dir.mkdir(exist_ok=True)
    reports = []

    for path in sys.argv[1:]:
        try:
            with open(path, 'r', encoding='utf-8') as f:
                html = f.read()
            soup = BeautifulSoup(html, 'html.parser')
            style = soup.find('style')
            body = soup.find('body')
            content = str(style) + str(body)
            h1 = soup.find('h1')
            h1_text = h1.get_text() if h1 else ""
            if "Preprocessing" in h1_text:
                report_type = "preprocessing"
            elif "Classification" in h1_text:
                report_type = "classification"
            elif "Topic" in h1_text:
                report_type = "topic_modeling"
            else:
                report_type = ""
            reports.append({
                "title": Path(path).stem,
                "content": content,
                "report_type": report_type,

            })
        except FileNotFoundError:
            print(f'File {path} not found')
            sys.exit(1)

    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(Path(__file__).resolve().parent)),
        autoescape=jinja2.select_autoescape(enabled_extensions=('html', 'htm', 'j2', 'xml')),
    )
    merged_reports_template = env.get_template(template_path)
    html = merged_reports_template.render(reports=reports)

    out_file = merged_reports_save_dir / f'merged_report_{datetime.today().strftime("%Y-%m-%d_%H-%M-%S")}.html'
    with open(out_file, 'w', encoding='utf-8') as f:
        f.write(html)
