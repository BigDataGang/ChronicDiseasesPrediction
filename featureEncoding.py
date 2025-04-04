import pandas as pd
import numpy as np
import pyreadstat
from sklearn.model_selection import KFold

# Load the SAS file
def load_data(file_path):
    df, meta = pyreadstat.read_sas7bdat(file_path)
    return df

# Delete Proxy Skipped data
def drop_proxy_skipped(df):
    df = df.drop(df[df.AJ31 == -2].index)
    df = df.replace(-1, np.nan)
    return df

# feature encoding
def multi_target_encode_kfold(data, features, target, n_splits=5, seed=42):
    df = data.copy()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    encoding_maps = {}

    for feature in features:
        col_encoded = feature + '_te'
        df[col_encoded] = np.nan

        for train_idx, valid_idx in kf.split(df):
            train_fold, valid_fold = df.iloc[train_idx], df.iloc[valid_idx]
            means = train_fold.groupby(feature)[target].mean()
            df.loc[df.index[valid_idx], col_encoded] = df.loc[df.index[valid_idx], feature].map(means)

        encoding_maps[feature] = df.groupby(feature)[target].mean().to_dict()

    return df, encoding_maps

def preprocess_features(df, target_column):
    df = df.copy()

    ### --- NUMCIG: 吸烟量 --- ###
    numcig_map = {
        1: 0,
        2: 1,
        3: 2,
        4: 3,
        5: 4,
        6: 5
    }
    df['NUMCIG_encoded'] = df['NUMCIG'].map(numcig_map)

    # AC208: 最近饮酒时间（距离越近值越小）
    ac208_map = {
        0: 3,  # Never
        1: 0,
        2: 1,
        3: 2
    }
    df['AC208_encoded'] = df['AC208'].map(ac208_map)

    # AE15A: 吸烟频率（越频繁值越大）
    ae15a_map = {
        1: 2,
        2: 1,
        3: 0,
        -1: np.nan
    }
    df['AE15A_encoded'] = df['AE15A'].map(ae15a_map)

    # MARIT: 婚姻状态
    df['MARIT_encoded'] = df['MARIT'].replace({1: 0, 2: 1, 3: 2})

    # AJ29: 紧张频率（越紧张值越大）
    aj29_map = {
        1: 5,
        2: 4,
        3: 3,
        4: 2,
        5: 1
    }
    df['AJ29_encoded'] = df['AJ29'].map(aj29_map)

    # AC117V2: 大麻使用频率（估算天数）
    ac117v2_days_map = {
        -1: np.nan,
        1: 0,
        2: 1.5,
        3: 4,
        4: 7.5,
        5: 15,
        6: 25,
        7: 30
    }
    df['AC117V2_days'] = df['AC117V2'].map(ac117v2_days_map)

    # SRAGE_P1: 年龄段 → 中位数
    srage_map = {
        18: 21.5,
        26: 27.5,
        30: 32,
        35: 37,
        40: 42,
        45: 47,
        50: 52,
        55: 57,
        60: 62,
        65: 67,
        70: 72,
        75: 77,
        80: 82,
        85: 87
    }
    df['SRAGE_encoded'] = df['SRAGE_P1'].map(srage_map)

    # 高维类别特征：目标编码
    high_card_features = ['OCCMAIN2', 'OMBSRR_P1', 'HOUSETYPE']
    for col in high_card_features:
        df[col] = df[col].replace(99, np.nan)

    df_encoded, encoding_maps = multi_target_encode_kfold(
        data=df,
        features=high_card_features,
        target=target_column
    )

    for col in high_card_features:
        df[col + '_te'] = df_encoded[col + '_te']

    return df, encoding_maps

PATH = 'ADULT SAS/adult.sas7bdat'

# List of feature columns
SELECTED_FEATURES = [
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

DISEASE_COLUMNS = ["AB154", "AB17", "AB22V2", "AB29V2", "AB34"]

if __name__ == "__main__":
    df = load_data(PATH)
    disease = df[DISEASE_COLUMNS]
    data = df[SELECTED_FEATURES+DISEASE_COLUMNS]
    data = drop_proxy_skipped(data)
    # 预测目标疾病
    targets = "AB154"
    features, encoding_maps = preprocess_features(data, targets)
    print(features.columns)

