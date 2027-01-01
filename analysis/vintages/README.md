# State unemployment rates from the archived monthly releases

The BLS panel contains 12,672 seasonally adjusted unemployment rates, in percent, for 48 contiguous US states and 264 reference months from January 2003 through December 2024. The rate is recorded to one decimal place as printed. A value of 3.4 means 3.4%. The state code is the US postal abbreviation. Alaska, Hawaii and the District of Columbia are outside this panel.

## Source and timing

US Bureau of Labor Statistics, State Employment and Unemployment, formerly Regional and State Employment and Unemployment. The 263 archived bulletins were retrieved from the Federal Reserve Bank of St. Louis FRASER collection on 1 January 2027. Their printed release dates range from 20 March 2003 to 28 January 2025.

- [FRASER title 9619](https://fraser.stlouisfed.org/title/state-employment-unemployment-9619) holds the public BLS documents. Use the exact file URLs in sources.csv to identify each bulletin. The extraction uses the printed month, table heading and release date in the document. Some older FRASER issue labels disagree with the printed dates.
- [BLS archive and publication exceptions](https://www.bls.gov/bls/news-release/laus.htm) documents the table renumbering and the 2013 exception. The state table of seasonally adjusted labour force and unemployment is Table 3 through December 2016 (167 issues) and Table 1 from January 2017 (96 issues).

In preliminary.csv, date identifies the reference month by its first day. release_date is the day printed on the bulletin. The two are distinct. The file deliberately freezes the earliest monthly estimate in these archival state bulletins. It does not reconstruct every revision known at later forecast origins. The panel supports an exercise with historical releases and cannot establish exactly what a particular analyst observed at the time. BLS may reissue a document. Its preserved text can include corrections. For example, the 21 August 2009 bulletin marks corrected cells and notes that the seasonally adjusted unemployment rates for July were unchanged. The state rates come from the printed percent column, not a ratio computed from rounded counts.

Each flag records how the value was obtained.

- p indicates the rightmost estimate explicitly labelled preliminary (239 months).
- current_column identifies the rightmost contemporaneous estimate in 2006 and 2007 (24 months). These columns lacked a p marker. Do not classify them as final solely because the marker was absent.
- no_p_release_first_public_final occurs only for September 2013. No September bulletin was issued. Its final estimates first appeared in the preceding-month column of the [October bulletin, 22 November 2013](https://fraser.stlouisfed.org/files/docs/releases/laus/laus_20131122.pdf). The September and October values have the same release date. A one-month forecast from the September release to the October release cannot be evaluated as a genuinely earlier prediction. Any calendar implementation should compare publication dates as well as reference periods.

## Reproduction

Run the following from this folder using Python 3.12 with assertions enabled.

    python archive.py
    python archive.py --write reconstructed.csv

The offline script requires the Python standard library. It reads the frozen excerpts in evidence.jsonl.gz, verifies all pairs of report and publication dates, checks the state names, month headings and 12 numeric fields, and reconstructs all values. Each extracted row contains four labour-force counts, four unemployment counts and four unemployment rates. Rates are compared with the approximate ratios of the counts as a transcription check. The absolute difference must be below 0.07 percentage points, allowing for printed rounding of the counts. The compressed excerpts store only the relevant table header, state rows, printed dates and filenames, with whitespace normalized. For the 29 March 2013 PDF the last three date labels occur at the end of the text layer on page 10 and are identified separately. A source row marked with a correction prefix c retains that prefix in the excerpt.

The optional commands below require PyMuPDF 1.28.2 for PDF extraction. The first accepts a folder containing original files. The second retrieves missing originals from FRASER into the named folder, one file at a time. Both verify the exact SHA-256 hashes in sources.csv and verify the stored excerpts against the documents. Each page is the ordinary one-based position in the PDF. A text file uses the table number instead. Full publisher files are omitted from this compact package.

    python archive.py --raw PATH_TO_ORIGINALS
    python archive.py --download PATH_TO_EMPTY_DIRECTORY

The optional command below uses pandas and the matching FRED-SD rate matrices prepared separately for a cross-check. This is a consistency check across distribution channels for the same BLS series. No observations in this panel were supplied by FRED-SD.

    python archive.py --fredsd PATH_TO_FREDSD_MATRICES

Across the FRED-SD monthly files dated June 2007 through January 2025, the comparison took each file's latest complete row for the 48 states and retained the earliest appearance of each distinct reference month among those rows. All 9,312 rates from 194 distinct reference months matched. Other months have no coverage in this check. The optional comparison expects CSV files named YYYY-MM.csv with a date column and state postal abbreviations. The check log audit.txt records the verified results with the original publisher files and comparison matrices.

