# Unemployment watchlist stability

Replication materials for *Testing the stability of unemployment watchlists for regional economic digital twins*.

How much does a five-state watchlist change when an analyst substitutes revised unemployment rates for the estimates in archived bulletins? How much does it change when a map of state borders is replaced by commuting flows?

The comparison covers the 48 contiguous US states and 60 target months from January 2020 to December 2024. Each cell below gives the mean number of places replaced out of five. The first comparison fixes the border map. Each of the last two holds one data history fixed.

| Forecast horizon and baseline | Change data history | Change map, bulletin rates | Change map, revised rates |
|---|---:|---:|---:|
| One month, linear | 4.13 | 0.38 | 1.21 |
| One month, boosted trees | 4.09 | 1.76 | 1.07 |
| Three months, linear | 3.93 | 0.50 | 1.71 |
| Three months, boosted trees | 4.00 | 1.67 | 1.38 |

[Table 9 data](analysis/results/contrast_blocks.csv) · [Figure 9](paper/figures/comparison.svg) · [All figures](paper/figures) · [Evidence for each table and figure](evidence.csv)

![Number of reviewed states replaced by changing the data, the map, the recent inputs or the fitted rule](paper/figures/comparison.svg)

## Reproduce the analysis

Download the repository as a ZIP or clone it. Run these commands in the project root using a fresh Python 3.12 environment. The integrity check requires only the Python standard library. Run it before regenerating any files.

```bash
python verify_files.py
python -m pip install -r requirements.txt
python analysis/replicate.py
```

The reference environment used Python 3.12.4. The analysis runs offline once its dependencies are installed. It overwrites results in the working copy. To reproduce from scratch, start with a fresh copy and an empty `analysis/results` directory. Keep the inputs and `paper/figures` directory. Expected outputs include 45 research CSVs, nine figures and a numerical audit. Use a normal Python interpreter with assertions enabled.

## Check results without refitting the entire study

| Command | Coverage |
|---|---|
| `python analysis/check.py` | Revised state series, geography, forecasts and list membership |
| `python analysis/verify_new.py` | Network calculations and thresholds for changes in list membership |
| `python analysis/verify_contrast.py` | Matched monthly comparisons and block resampling intervals |
| `python analysis/vintages/archive.py` | 12,672 state-month observations from 263 archived bulletins |

## Data and interpretation

- [Source manifest](sources.csv) records retrieval dates, original links and file digests. The underlying state series are from the US Bureau of Labor Statistics, Local Area Unemployment Statistics, retrieved via FRED, Federal Reserve Bank of St. Louis, on 1 January 2027. The [release notes](analysis/vintages/README.md) document the BLS bulletins preserved by FRASER and the FRED-SD cross-check.
- The [commuting matrices](analysis/flows/SOURCES.md) aggregate US Census Bureau flows to states. The three original county files are available separately from the linked providers for optional reconstruction. The default run uses the supplied matrices.
- The border graph and state polygons come from the PySAL developers’ [libpysal us_income example](https://github.com/pysal/libpysal/tree/main/libpysal/examples/us_income). See the [upstream notice](analysis/PySAL-LICENSE.txt).
- The archived bulletins preserve early estimates that can include corrections. The replay cannot reconstruct every agency database as it existed on the day of a decision. Changes in membership do not establish the value of an investigation or a causal policy effect.

Read the [analysis guide](GUIDE.md) for variable definitions, seeds and sensitivity checks. The [follow-up design](extension_plan.md) records which comparisons were specified after looking at the original sample. Input data and third-party materials retain their respective terms.

