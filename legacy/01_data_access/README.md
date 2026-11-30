# Data access scripts (01_data_access)

Short descriptions of the utilities in this folder and how to use them.

- `01_download_norkyst800.py`

  - Downloads Norkyst z-depth NetCDF files for a date range. Uses streaming download and writes to the configured output folder.
- `02_get_norkyst800_indexes.py`

  - Extracts indexes or subsets from Norkyst files for the station locations. Prepares data used by downstream preprocessing.

Note on data provenance

- The file `toxins_spatialqcapplied.csv` used by the project was retrieved from another project. Add provenance details here (source, date, contact) as needed:

  [PROVENANCE NOTES — write details here]
