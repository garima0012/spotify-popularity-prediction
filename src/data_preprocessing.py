import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def load_data(url_or_path):
    df = pd.read_csv(url_or_path)
    print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} cols")
    return df

def clean_data(df):
    drop_cols = ['track_id', 'track_name', 'track_artist', 'track_album_id',
                 'track_album_name', 'track_album_release_date',
                 'playlist_name', 'playlist_id']
    drop_cols = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=drop_cols)
    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col].astype(str))
    df = df.dropna(subset=['popularity'])
    df = df.fillna(df.median(numeric_only=True))
    print(f"Cleaned: {df.shape}")
    return df
