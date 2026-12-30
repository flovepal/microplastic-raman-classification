from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d


# ============================================================
# 1. PROJECT PATH
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_DIR / "datasets"
OUTPUT_DIR = PROJECT_DIR / "processed"

OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. DATASET PATHS
# ============================================================

# Your Excel metadata file
METADATA_FILE = (
    DATASET_DIR /
    "SLoPP and SLoPP-E Spectra Itemized_Public.xlsx"
)

# The two actual spectrum folders
SLOPP_DIR = DATASET_DIR / "SLoPP"
SLOPP_E_DIR = DATASET_DIR / "SLoPP-E"


# ============================================================
# 3. CHECK PATHS
# ============================================================

print("=" * 70)
print("SLoPP / SLoPP-E RAMAN DATA PREPARATION")
print("=" * 70)

print("\nProject directory:")
print(PROJECT_DIR)

print("\nDataset directory:")
print(DATASET_DIR)

if not METADATA_FILE.exists():
    raise FileNotFoundError(
        f"\nMetadata Excel file not found:\n{METADATA_FILE}"
    )

if not SLOPP_DIR.exists():
    raise FileNotFoundError(
        f"\nSLoPP folder not found:\n{SLOPP_DIR}"
    )

if not SLOPP_E_DIR.exists():
    raise FileNotFoundError(
        f"\nSLoPP-E folder not found:\n{SLOPP_E_DIR}"
    )

print("\nAll required paths found.")


# ============================================================
# 4. LOAD EXCEL METADATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING METADATA")
print("=" * 70)

excel_data = pd.ExcelFile(METADATA_FILE)

print("\nExcel sheets:")
print(excel_data.sheet_names)

metadata_frames = []

for sheet in excel_data.sheet_names:

    df = pd.read_excel(
        METADATA_FILE,
        sheet_name=sheet
    )

    if len(df) == 0:
        continue

    df["Dataset"] = sheet

    metadata_frames.append(df)


metadata = pd.concat(
    metadata_frames,
    ignore_index=True
)

metadata.columns = (
    metadata.columns
    .astype(str)
    .str.strip()
)

print("\nMetadata shape:")
print(metadata.shape)

print("\nColumns:")
for column in metadata.columns:
    print(f"  - {column}")


# ============================================================
# 5. REQUIRED COLUMNS
# ============================================================

ID_COLUMN = "Library ID"
POLYMER_COLUMN = "Polymer"

if ID_COLUMN not in metadata.columns:
    raise ValueError(
        f"Column '{ID_COLUMN}' was not found."
    )

if POLYMER_COLUMN not in metadata.columns:
    raise ValueError(
        f"Column '{POLYMER_COLUMN}' was not found."
    )


# ============================================================
# 6. CREATE METADATA LOOKUP
# ============================================================

metadata_lookup = {}

for _, row in metadata.iterrows():

    library_id = str(
        row[ID_COLUMN]
    ).strip()

    metadata_lookup[library_id] = row


metadata_ids = list(
    metadata_lookup.keys()
)


# ============================================================
# 7. FIND ONLY REAL RAMAN TXT FILES
# ============================================================

print("\n" + "=" * 70)
print("SEARCHING FOR RAMAN SPECTRA")
print("=" * 70)

slopp_txt_files = list(
    SLOPP_DIR.rglob("*.txt")
)

slopp_e_txt_files = list(
    SLOPP_E_DIR.rglob("*.txt")
)

txt_files = (
    slopp_txt_files +
    slopp_e_txt_files
)

print(f"\nSLoPP TXT files:   {len(slopp_txt_files)}")
print(f"SLoPP-E TXT files: {len(slopp_e_txt_files)}")
print(f"Total TXT files:   {len(txt_files)}")


# ============================================================
# 8. READ RAMAN SPECTRUM
# ============================================================

def read_raman_file(filepath):

    """
    Reads a two-column Raman TXT file.

    Column 1 = Raman shift
    Column 2 = intensity
    """

    try:

        data = pd.read_csv(
            filepath,
            sep=r"\s+",
            header=None,
            comment="#",
            engine="python"
        )

    except Exception as error:

        print(
            f"\nERROR reading {filepath.name}: "
            f"{error}"
        )

        return None

    if data.shape[1] < 2:

        print(
            f"\nInvalid spectrum: {filepath.name}"
        )

        return None

    data = data.iloc[:, :2]

    data.columns = [
        "Raman_Shift",
        "Intensity"
    ]

    data["Raman_Shift"] = pd.to_numeric(
        data["Raman_Shift"],
        errors="coerce"
    )

    data["Intensity"] = pd.to_numeric(
        data["Intensity"],
        errors="coerce"
    )

    data = data.dropna()

    data = data.drop_duplicates(
        subset="Raman_Shift"
    )

    data = data.sort_values(
        "Raman_Shift"
    )

    if len(data) < 10:

        print(
            f"\nToo few data points: "
            f"{filepath.name}"
        )

        return None

    return data


# ============================================================
# 9. MATCH FILE TO LIBRARY ID
# ============================================================

def find_library_id(filepath):

    """
    Attempts to match the filename to Library ID.

    Matching strategy:

    1. Exact filename stem
    2. Library ID contained in filename
    """

    filename = filepath.stem

    # Exact match
    if filename in metadata_ids:
        return filename

    # Contained match
    filename_lower = filename.lower()

    for library_id in metadata_ids:

        if str(library_id).lower() in filename_lower:
            return library_id

    return None


# ============================================================
# 10. COLLECT SPECTRA
# ============================================================

print("\n" + "=" * 70)
print("MATCHING SPECTRA TO METADATA")
print("=" * 70)

spectra = []

unmatched_files = []

failed_files = []

matched_ids = set()


for i, filepath in enumerate(txt_files):

    print(
        f"\rProcessing "
        f"{i + 1}/{len(txt_files)}: "
        f"{filepath.name[:70]}",
        end="",
        flush=True
    )

    library_id = find_library_id(
        filepath
    )

    if library_id is None:

        unmatched_files.append(
            filepath
        )

        continue

    spectrum = read_raman_file(
        filepath
    )

    if spectrum is None:

        failed_files.append(
            filepath
        )

        continue

    metadata_row = metadata_lookup[
        library_id
    ]

    dataset_name = str(
        metadata_row.get(
            "Dataset",
            "Unknown"
        )
    )

    spectra.append(
        {
            "library_id": library_id,
            "filepath": filepath,
            "spectrum": spectrum,
            "metadata": metadata_row,
            "dataset": dataset_name
        }
    )

    matched_ids.add(
        library_id
    )


print("\n")


# ============================================================
# 11. MATCHING REPORT
# ============================================================

print("=" * 70)
print("SPECTRUM MATCHING REPORT")
print("=" * 70)

print(
    f"\nMetadata entries:        {len(metadata)}"
)

print(
    f"TXT files found:        {len(txt_files)}"
)

print(
    f"Successfully processed: {len(spectra)}"
)

print(
    f"Unmatched TXT files:    {len(unmatched_files)}"
)

print(
    f"Failed TXT files:       {len(failed_files)}"
)

print(
    f"Matched metadata IDs:   {len(matched_ids)}"
)


# ============================================================
# 12. SAVE UNMATCHED FILE REPORT
# ============================================================

unmatched_report = (
    OUTPUT_DIR /
    "unmatched_spectrum_files.csv"
)

pd.DataFrame(
    {
        "filepath": [
            str(x)
            for x in unmatched_files
        ]
    }
).to_csv(
    unmatched_report,
    index=False
)


if unmatched_files:

    print("\nUNMATCHED FILES:")

    for filepath in unmatched_files:
        print(
            "  ",
            filepath.name
        )


# ============================================================
# 13. CHECK WHICH METADATA ENTRIES HAVE NO SPECTRUM
# ============================================================

metadata_ids_set = set(
    metadata_ids
)

missing_spectrum_ids = (
    metadata_ids_set -
    matched_ids
)

missing_metadata_report = (
    OUTPUT_DIR /
    "metadata_without_spectrum.csv"
)

missing_rows = metadata[
    metadata[ID_COLUMN]
    .astype(str)
    .str.strip()
    .isin(missing_spectrum_ids)
]

missing_rows.to_csv(
    missing_metadata_report,
    index=False
)

print(
    f"\nMetadata entries without "
    f"matched spectra: "
    f"{len(missing_rows)}"
)


# ============================================================
# 14. CREATE INITIAL LABEL MAPPING
# ============================================================

def normalize_polymer_label(label):

    """
    Normalizes obvious naming duplicates.

    IMPORTANT:
    We deliberately DO NOT merge copolymers,
    oxidized polymers, etc.
    """

    if pd.isna(label):
        return "Unknown"

    label = str(label).strip()

    mapping = {

        # Polyethylene
        "PE": "PE",
        "Polyethylene": "PE",

        # Polypropylene
        "PP": "PP",
        "Polypropylene": "PP",

        # Polystyrene
        "PS": "PS",
        "Polystyrene": "PS",

        # PVC
        "PVC": "PVC",
        "Polyvinylchloride": "PVC",

        # Polycarbonate
        "PC": "PC",
        "Polycarbonate": "PC",

        # PMMA
        "PMMA": "PMMA",
        "Polymethyl methacrylate": "PMMA",

        # Polyamide / Nylon
        "Nylon": "Polyamide",
        "Polyamide": "Polyamide",

        # Polyurethane
        "PU": "Polyurethane",
        "Polyurethane": "Polyurethane",

        # Cellulose acetate
        "Cellulose Acetate": "Cellulose Acetate",
        "Cellulose acetate": "Cellulose Acetate",

        # ABS
        "ABS": "ABS",
        "Acrylonitrile butadiene styrene":
            "ABS",
        "Acrylonitrile Butadiene Styrene":
            "ABS",
    }

    return mapping.get(
        label,
        label
    )


# ============================================================
# 15. BUILD SAMPLE METADATA TABLE
# ============================================================

sample_metadata = []

for item in spectra:

    row = item["metadata"]

    original_label = row[
        POLYMER_COLUMN
    ]

    normalized_label = (
        normalize_polymer_label(
            original_label
        )
    )

    sample_metadata.append(
        {
            "Library_ID":
                item["library_id"],

            "Dataset":
                item["dataset"],

            "Filename":
                item["filepath"].name,

            "Original_Polymer":
                original_label,

            "Normalized_Polymer":
                normalized_label,

            "Colour":
                row.get(
                    "Colour",
                    np.nan
                ),

            "Morphology":
                row.get(
                    "Morphology",
                    np.nan
                ),

            "Source":
                row.get(
                    "Source",
                    np.nan
                ),

            "Source_Type":
                row.get(
                    "Source Type",
                    np.nan
                ),

            "Laser_nm":
                row.get(
                    "Laser (nm)",
                    np.nan
                ),

            "Grating":
                row.get(
                    "Grating",
                    np.nan
                ),

            "Slit_um":
                row.get(
                    "Slit (um)",
                    np.nan
                ),

            "Filter_percent":
                row.get(
                    "Filter (%)",
                    np.nan
                ),

            "Hole_size_nm":
                row.get(
                    "Hole size (nm)",
                    np.nan
                ),

            "Acquisition_Time_s":
                row.get(
                    "Acq. Time (s)",
                    np.nan
                ),

            "Accumulation":
                row.get(
                    "Accumulation",
                    np.nan
                ),

            "Delay_s":
                row.get(
                    "Delay (s)",
                    np.nan
                )
        }
    )


sample_metadata_df = pd.DataFrame(
    sample_metadata
)


# ============================================================
# 16. SAVE LABEL MAPPING
# ============================================================

label_mapping = (
    sample_metadata_df[
        [
            "Original_Polymer",
            "Normalized_Polymer"
        ]
    ]
    .drop_duplicates()
    .sort_values(
        "Original_Polymer"
    )
)

label_mapping_file = (
    OUTPUT_DIR /
    "label_mapping.csv"
)

label_mapping.to_csv(
    label_mapping_file,
    index=False
)


print("\n" + "=" * 70)
print("POLYMER LABELS")
print("=" * 70)

print(
    label_mapping.to_string(
        index=False
    )
)


# ============================================================
# 17. SPECTRUM RANGE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("RAMAN RANGE ANALYSIS")
print("=" * 70)

range_rows = []

for item in spectra:

    spectrum = item["spectrum"]

    range_rows.append(
        {
            "Library_ID":
                item["library_id"],

            "Dataset":
                item["dataset"],

            "Polymer":
                normalize_polymer_label(
                    item["metadata"][
                        POLYMER_COLUMN
                    ]
                ),

            "Min_Shift":
                spectrum[
                    "Raman_Shift"
                ].min(),

            "Max_Shift":
                spectrum[
                    "Raman_Shift"
                ].max(),

            "Num_Points":
                len(spectrum)
        }
    )


ranges_df = pd.DataFrame(
    range_rows
)

range_report = (
    OUTPUT_DIR /
    "spectrum_range_report.csv"
)

ranges_df.to_csv(
    range_report,
    index=False
)

print(
    ranges_df[
        [
            "Min_Shift",
            "Max_Shift",
            "Num_Points"
        ]
    ].describe()
)


# ============================================================
# 18. FIND COMMON RAMAN RANGE
# ============================================================

global_min = (
    ranges_df[
        "Min_Shift"
    ].max()
)

global_max = (
    ranges_df[
        "Max_Shift"
    ].min()
)

print(
    f"\nCommon Raman range:"
)

print(
    f"{global_min:.2f} → "
    f"{global_max:.2f} cm^-1"
)


# ============================================================
# 19. CREATE COMMON RAMAN GRID
# ============================================================

# ============================================================
# 19. DEFINE FIXED RAMAN WINDOW
# ============================================================

# We use a fixed Raman fingerprint-region window
# that is covered by all 256 matched spectra.

RAMAN_START = 300.0
RAMAN_END = 1800.0

STEP = 2.0

common_grid = np.arange(
    RAMAN_START,
    RAMAN_END + STEP,
    STEP
)

print(
    f"\nSelected Raman window:"
)

print(
    f"{RAMAN_START:.1f} → "
    f"{RAMAN_END:.1f} cm^-1"
)

print(
    f"Grid spacing: "
    f"{STEP} cm^-1"
)

print(
    f"Number of grid points: "
    f"{len(common_grid)}"
)

# ============================================================
# 20. INTERPOLATE SPECTRA
# ============================================================

print("\n" + "=" * 70)
print("INTERPOLATING SPECTRA")
print("=" * 70)

processed_rows = []

excluded_spectra = []


for i, item in enumerate(spectra):

    spectrum = item["spectrum"]

    x = spectrum[
        "Raman_Shift"
    ].values

    y = spectrum[
        "Intensity"
    ].values

    # Need enough range
    if (
        x.min() > common_grid.min()
        or
        x.max() < common_grid.max()
    ):

        excluded_spectra.append(
            {
                "Library_ID":
                    item["library_id"],

                "Reason":
                    "Insufficient Raman range"
            }
        )

        continue


    interpolation_function = interp1d(
        x,
        y,
        kind="linear",
        bounds_error=False,
        fill_value=np.nan
    )

    intensity = (
        interpolation_function(
            common_grid
        )
    )


    # Check missing values
    nan_fraction = np.mean(
        np.isnan(intensity)
    )

    if nan_fraction > 0.05:

        excluded_spectra.append(
            {
                "Library_ID":
                    item["library_id"],

                "Reason":
                    f"Too many NaN values "
                    f"({nan_fraction:.2%})"
            }
        )

        continue


    # Fill tiny gaps
    intensity = (
        pd.Series(intensity)
        .interpolate(
            limit_direction="both"
        )
        .values
    )


    normalized_label = (
        normalize_polymer_label(
            item["metadata"][
                POLYMER_COLUMN
            ]
        )
    )


    row = {

        "Library_ID":
            item["library_id"],

        "Dataset":
            item["dataset"],

        "Filename":
            item["filepath"].name,

        "Polymer":
            normalized_label,

        "Original_Polymer":
            item["metadata"][
                POLYMER_COLUMN
            ],

        "Colour":
            item["metadata"].get(
                "Colour",
                np.nan
            ),

        "Morphology":
            item["metadata"].get(
                "Morphology",
                np.nan
            ),

        "Source":
            item["metadata"].get(
                "Source",
                np.nan
            ),

        "Source_Type":
            item["metadata"].get(
                "Source Type",
                np.nan
            ),

        "Laser_nm":
            item["metadata"].get(
                "Laser (nm)",
                np.nan
            )
    }


    # Raman intensity features
    for j, value in enumerate(
        intensity
    ):

        row[
            f"Raman_{common_grid[j]:.1f}"
        ] = value


    processed_rows.append(
        row
    )


# ============================================================
# 21. SAVE EXCLUDED SPECTRA
# ============================================================

excluded_file = (
    OUTPUT_DIR /
    "excluded_spectra.csv"
)

pd.DataFrame(
    excluded_spectra
).to_csv(
    excluded_file,
    index=False
)


# ============================================================
# 22. FINAL ML DATASET
# ============================================================

final_df = pd.DataFrame(
    processed_rows
)


print("\n" + "=" * 70)
print("FINAL DATASET")
print("=" * 70)

print(
    f"\nSamples: "
    f"{len(final_df)}"
)

print(
    f"Raman features: "
    f"{len(common_grid)}"
)

print(
    f"Polymer classes: "
    f"{final_df['Polymer'].nunique()}"
)


# ============================================================
# 23. CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("POLYMER DISTRIBUTION")
print("=" * 70)

class_counts = (
    final_df[
        "Polymer"
    ]
    .value_counts()
)

print(
    class_counts.to_string()
)


class_distribution_file = (
    OUTPUT_DIR /
    "class_distribution.csv"
)

class_counts.to_csv(
    class_distribution_file,
    header=[
        "Number_of_Spectra"
    ]
)


# ============================================================
# 24. SAVE ML DATASET
# ============================================================

ml_dataset_file = (
    OUTPUT_DIR /
    "SLoPP_SLoPP-E_ML_ready.csv"
)

final_df.to_csv(
    ml_dataset_file,
    index=False
)

print(
    f"\nML dataset saved to:"
)

print(
    ml_dataset_file
)


# ============================================================
# 25. SAVE COMMON RAMAN GRID
# ============================================================

grid_file = (
    OUTPUT_DIR /
    "common_raman_grid.csv"
)

pd.DataFrame(
    {
        "Raman_Shift_cm-1":
            common_grid
    }
).to_csv(
    grid_file,
    index=False
)


# ============================================================
# 26. PLOT 1 — RANDOM RAW SPECTRA
# ============================================================

print("\nCreating diagnostic plots...")


plt.figure(
    figsize=(12, 6)
)

# Plot up to 10 spectra
number_to_plot = min(
    10,
    len(spectra)
)

rng = np.random.default_rng(
    42
)

selected_indices = rng.choice(
    len(spectra),
    size=number_to_plot,
    replace=False
)

for index in selected_indices:

    item = spectra[index]

    spectrum = item["spectrum"]

    label = normalize_polymer_label(
        item["metadata"][
            POLYMER_COLUMN
        ]
    )

    plt.plot(
        spectrum["Raman_Shift"],
        spectrum["Intensity"],
        linewidth=1,
        label=label
    )


plt.xlabel(
    "Raman Shift (cm⁻¹)"
)

plt.ylabel(
    "Intensity"
)

plt.title(
    "Random Raw SLoPP / SLoPP-E Raman Spectra"
)

plt.legend(
    fontsize=7,
    ncol=2
)

plt.tight_layout()

raw_plot = (
    OUTPUT_DIR /
    "01_random_raw_spectra.png"
)

plt.savefig(
    raw_plot,
    dpi=300
)

plt.close()


# ============================================================
# 27. PLOT 2 — COMMON GRID SPECTRA
# ============================================================

plt.figure(
    figsize=(12, 6)
)

number_to_plot = min(
    10,
    len(processed_rows)
)

selected_rows = rng.choice(
    len(processed_rows),
    size=number_to_plot,
    replace=False
)

for index in selected_rows:

    row = processed_rows[index]

    intensity = np.array(
        [
            row[
                f"Raman_{x:.1f}"
            ]
            for x in common_grid
        ]
    )

    plt.plot(
        common_grid,
        intensity,
        linewidth=1,
        label=row["Polymer"]
    )


plt.xlabel(
    "Raman Shift (cm⁻¹)"
)

plt.ylabel(
    "Intensity"
)

plt.title(
    "Interpolated Raman Spectra on Common Grid"
)

plt.legend(
    fontsize=7,
    ncol=2
)

plt.tight_layout()

grid_plot = (
    OUTPUT_DIR /
    "02_interpolated_spectra.png"
)

plt.savefig(
    grid_plot,
    dpi=300
)

plt.close()


# ============================================================
# 28. PLOT 3 — CLASS DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(12, 7)
)

class_counts.sort_values(
    ascending=True
).plot(
    kind="barh"
)

plt.xlabel(
    "Number of Spectra"
)

plt.ylabel(
    "Polymer"
)

plt.title(
    "SLoPP / SLoPP-E Polymer Class Distribution"
)

plt.tight_layout()

class_plot = (
    OUTPUT_DIR /
    "03_class_distribution.png"
)

plt.savefig(
    class_plot,
    dpi=300
)

plt.close()


# ============================================================
# 29. PLOT 4 — RAMAN RANGE
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.scatter(
    ranges_df["Min_Shift"],
    ranges_df["Max_Shift"],
    alpha=0.7
)

plt.xlabel(
    "Minimum Raman Shift (cm⁻¹)"
)

plt.ylabel(
    "Maximum Raman Shift (cm⁻¹)"
)

plt.title(
    "Raman Shift Range of Individual Spectra"
)

plt.tight_layout()

range_plot = (
    OUTPUT_DIR /
    "04_raman_range.png"
)

plt.savefig(
    range_plot,
    dpi=300
)

plt.close()


# ============================================================
# 30. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PROCESSING COMPLETE")
print("=" * 70)

print(
    f"""
Raw metadata entries:       {len(metadata)}
Raman TXT files found:      {len(txt_files)}
Successfully matched:       {len(spectra)}
Unmatched files:             {len(unmatched_files)}
Failed files:                {len(failed_files)}
Final ML samples:            {len(final_df)}
Polymer classes:             {final_df['Polymer'].nunique()}
Raman features/sample:      {len(common_grid)}
Raman range:                {common_grid.min():.1f}
                             →
                             {common_grid.max():.1f} cm^-1
"""

)

print("Output files:")

for file in sorted(
    OUTPUT_DIR.iterdir()
):

    if file.is_file():

        print(
            f"  {file.name}"
        )

print("\nDone.")