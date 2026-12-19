# Privacy-Safe Synthetic Student Data

CS455 Big Data Analytics project, MSA University. Supervised by Dr. Rabab Nabawy.

**Team:** Shahd Ahmed Dardir (246729) · Islam Adel Abdelmonem (243033)

## What this project does

Real student data (education, health, work) is useful for research, but it is private.
We make **synthetic data**: new, fake students with the same patterns as real ones, but no real person inside.

1. **Apache Spark** prepares the full **14.5 GB** U.S. Census release (15.9M people, 7.6M households) into a clean table of **1,253,409 students** aged 16–30 (Bronze → Silver → Gold).
2. Two generators learn from samples of 10k, 100k and 500k real students:
   - **Gaussian Copula**: the baseline (statistical model).
   - **CTGAN**: the proposed model (a GAN for tables).
3. We check each fake dataset for **realism** (SDV quality score) and **privacy** (exact copies, and distance to the closest real record).
4. A **Plotly dashboard** shows the results.

## Files in this repo

| File | What it is |
|---|---|
| `synthetic_students.ipynb` | The full notebook with all outputs (Parts A–E) |
| `make_dashboard.py` | Builds the Plotly dashboard from the result CSVs |
| `dashboard.html` | The finished dashboard. Download it and open it in a browser |
| `results.zip` | Result tables (CSV) used by the dashboard and the report. Unzip to use them |
| `requirements.txt` | Python packages |
| `BigData_Project_Report.docx` | The final report |

The data is **not** in this repo because it is too big. The notebook downloads it from the U.S. Census Bureau:

- Persons: https://www2.census.gov/programs-surveys/acs/data/pums/2023/5-Year/csv_pus.zip
- Households: https://www2.census.gov/programs-surveys/acs/data/pums/2023/5-Year/csv_hus.zip

Source: ACS 2019–2023 5-Year PUMS (public and already anonymized).

## How to run it again

You need **Google Colab Pro**, because the free runtime is too small, and about 40 GB of free disk in the runtime.

**Step 1: Spark part (Parts A, B, C). High-RAM CPU runtime.**

1. Open `synthetic_students.ipynb` in Google Colab.
2. Choose *Runtime → Change runtime type → CPU, High-RAM*. We used 8–12 cores and 50–52 GB of RAM.
3. Run the cells in order from **A1 to C7**:
   - **A:** download the data (about 8 min), then save it as Bronze Parquet.
   - **B:** clean, decode, join, quarantine, then write Silver and Gold. **B6** copies Gold to Google Drive (`MyDrive/BigDataProject`).
   - **C:** EDA, Gold tables, Spark speed tests (C6 takes about 10–15 min). **C7** saves the results to Drive.

**Step 2: Model part (Parts D, E). GPU runtime.**

1. Choose *Runtime → Change runtime type → GPU (L4)*. The runtime restarts, so files outside Drive are lost. That is why Gold was saved to Drive.
2. Run **D1 to E3**. D1 reads Gold back from Drive.
   - **D4 and D4b** train the 6 models. CTGAN on 500k rows takes about 33 min.
   - **E1** measures realism, **E2** measures privacy, and **E3** saves the tables.

**Step 3: Dashboard.**

1. Run the export cell. It writes the CSVs to `/content/powerbi` and saves `powerbi_data.zip`.
2. Upload `make_dashboard.py` to `/content`, then run `%run /content/make_dashboard.py`.
3. It shows the dashboard and downloads `dashboard.html`.

## Main results

| Model (training rows) | Realism (quality score) | Exact copies | Distance to closest real record |
|---|---|---|---|
| Gaussian Copula (500k) | 85.7% | 0.00% | 0.092 |
| CTGAN (500k) | **89.8%** | 0.44% | 0.033 |
| Real data (reference) | 99.1% | 23.72% | 0.004 |

- CTGAN gets better with more data (84.7% → 89.8%), and beats the baseline from 100k rows.
- No model copied real students the way real new students "match" each other.
- Spark: Parquet was 9.5× faster than CSV, and 4 cores were 2.69× faster than 1.

## Tools

Python, Apache Spark 3.5.5 (PySpark), SDV 2.2.0 (Gaussian Copula, CTGAN), pandas, scikit-learn, Plotly, matplotlib, Google Colab Pro (CPU High-RAM and NVIDIA L4 GPU).

## References

1. L. Xu, M. Skoularidou, A. Cuesta-Infante, K. Veeramachaneni. "Modeling Tabular Data using Conditional GAN." NeurIPS 2019.
2. C. Little, M. Elliot, R. Allmendinger. "Comparing the utility and disclosure risk of synthetic data with samples of microdata." arXiv:2207.03339, 2022.
3. T. Stadler, B. Oprisanu, C. Troncoso. "Synthetic Data – Anonymisation Groundhog Day." USENIX Security 2022.
