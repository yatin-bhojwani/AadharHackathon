"""
Convert Markdown report to PDF with embedded images.
"""

import markdown
from weasyprint import HTML, CSS
from pathlib import Path
import re

REPORT_PATH = Path(__file__).parent.parent / "SUBMISSION_REPORT.md"
PLOTS_DIR = Path(__file__).parent.parent / "plots"
OUTPUT_PATH = Path(__file__).parent.parent / "SUBMISSION_REPORT.pdf"

CSS_STYLE = """
@page {
    margin: 2cm;
    size: A4;
}

body {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    font-size: 11pt;
    line-height: 1.6;
    color: #333;
}

h1 {
    color: #1a5276;
    border-bottom: 2px solid #1a5276;
    padding-bottom: 10px;
    page-break-before: always;
}

h1:first-of-type {
    page-break-before: avoid;
}

h2 {
    color: #2874a6;
    margin-top: 20px;
}

h3 {
    color: #3498db;
}

table {
    border-collapse: collapse;
    width: 100%;
    margin: 15px 0;
}

th, td {
    border: 1px solid #ddd;
    padding: 8px;
    text-align: left;
}

th {
    background-color: #3498db;
    color: white;
}

tr:nth-child(even) {
    background-color: #f9f9f9;
}

code {
    background-color: #f4f4f4;
    padding: 2px 6px;
    border-radius: 3px;
    font-family: 'Consolas', monospace;
    font-size: 10pt;
}

pre {
    background-color: #2d2d2d;
    color: #f8f8f2;
    padding: 15px;
    border-radius: 5px;
    overflow-x: auto;
    font-size: 9pt;
    line-height: 1.4;
}

pre code {
    background-color: transparent;
    color: inherit;
}

img {
    max-width: 100%;
    height: auto;
    display: block;
    margin: 20px auto;
    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
}

blockquote {
    border-left: 4px solid #3498db;
    margin: 15px 0;
    padding: 10px 20px;
    background-color: #f9f9f9;
}

.page-break {
    page-break-after: always;
}
"""

def convert_image_paths(content):
    """Convert image references to absolute paths."""
    def replace_image(match):
        alt_text = match.group(1)
        image_name = match.group(2)
        image_path = PLOTS_DIR / image_name
        if image_path.exists():
            return f'![{alt_text}](file://{image_path.absolute()})'
        return match.group(0)
    
    pattern = r'!\[([^\]]*)\]\(([^)]+\.png)\)'
    return re.sub(pattern, replace_image, content)


def main():
    print("Reading markdown file...")
    content = REPORT_PATH.read_text()
    
    print("Converting image paths...")
    content = convert_image_paths(content)
    
    print("Converting markdown to HTML...")
    html_content = markdown.markdown(
        content,
        extensions=['tables', 'fenced_code', 'codehilite']
    )
    
    # Wrap in HTML structure
    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Aadhaar Regional Infrastructure Gap Analysis</title>
    </head>
    <body>
        {html_content}
    </body>
    </html>
    """
    
    print("Generating PDF...")
    HTML(string=full_html).write_pdf(
        OUTPUT_PATH,
        stylesheets=[CSS(string=CSS_STYLE)]
    )
    
    print(f"PDF saved to: {OUTPUT_PATH}")
    print(f"File size: {OUTPUT_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
