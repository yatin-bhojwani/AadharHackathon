# Aadhaar Regional Infrastructure Gap Analysis

**UIDAI Hackathon Submission - January 2026**

## Team
- **Ritika Batra** - IIT Kanpur, B.Tech Electrical Engineering
- **Yatin Preetam Bhojwani** - IIT Kanpur, B.S. Statistics and Data Science

## What We Did

We analyzed Aadhaar enrolment and update data across India to find regions that might be underserved. Using statistical analysis, we developed a **Service Gap Index (SGI)** to rank states and identify districts that need more Aadhaar centers.

**Key Findings:**
- 13 districts significantly underperforming
- 5 priority states needing immediate attention (SGI < 25)
- Madhya Pradesh has the most underserved districts

## Links

- 📊 **Dashboard**: [aadhar-hackathon-flax.vercel.app](https://aadhar-hackathon-flax.vercel.app/)
- 📄 **Full Report**: See `SUBMISSION_REPORT.pdf`

## Running the Analysis

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install pandas numpy matplotlib seaborn scipy markdown weasyprint

# Run scripts in order
python scripts/data_preparation.py
python scripts/eda_analysis.py
python scripts/statistical_analysis.py

# Generate PDF report
python scripts/generate_pdf.py
```

## Project Structure

```
├── data/                  # Raw and processed data (not uploaded)
├── plots/                 # Generated visualizations (13 charts)
├── scripts/
│   ├── data_preparation.py
│   ├── eda_analysis.py
│   ├── statistical_analysis.py
│   └── generate_pdf.py
├── SUBMISSION_REPORT.md   # Full report (markdown)
└── SUBMISSION_REPORT.pdf  # Final submission
```

> **Note**: The `data/` folder is not uploaded to GitHub as the raw CSV files exceed 50MB. The data was provided by UIDAI as part of the hackathon.

## Tech Stack

Python, Pandas, NumPy, Matplotlib, SciPy, WeasyPrint
