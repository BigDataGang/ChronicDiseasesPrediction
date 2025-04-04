import pandas as pd
import pyreadstat

# Load the SAS file
file_path = 'adult_2023_sas/adult.sas7bdat'
df, meta = pyreadstat.read_sas7bdat(file_path)

print(df.head(10))

# List of feature columns
selected_features = [
    "AC117V2", "AC174", "AC207", "AC208", "AB150","AC212", "AC81C",
    "AD13V2", "AD32_P1", "AE15A", "AE7V2", "AF81",
    "AJ29", "AJ30", "AJ31", "AJ32", "AJ33", "AJ34",
    "DSTRS12", "DSTRSYR", "DISABILITY", "BINGE30",
    "ESMKCUR", "HOUSETYPE", "AQ1", "AQ12",
    "MARCUR", "MAREXPOSE", "MARIT", "MARIT2", "MARIT_45",
    "NUMCIG", "OCCMAIN2", "OMBSRR_P1",
    "RBMI", "SMKEXPOSE",
    "SMOKING", "SOCIAL2", "SRAGE_P1", "SRSEX",
    "TOBCUR", "UR_CLRT4", "WGHTK_P"
]

# List of disease columns
disease_columns = ["AB154", "AB17", "AB22V2", "AB29V2", "AB34"]

# Get selected features
features = df[selected_features]

# Delete Proxy Skipped data
features = features.drop(features[features.AJ31 == -2].index)

# feature encoding
