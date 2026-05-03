import pandas as pd

def engineer_features(df):
    if 'energy' in df.columns and 'danceability' in df.columns:
        df['energy_dance_ratio'] = df['energy'] / (df['danceability'] + 1e-5)
    if 'loudness' in df.columns and 'tempo' in df.columns:
        df['loudness_tempo'] = df['loudness'] * df['tempo']
    if 'acousticness' in df.columns and 'energy' in df.columns:
        df['acoustic_energy'] = df['acousticness'] * df['energy']
    if 'valence' in df.columns and 'danceability' in df.columns:
        df['mood_score'] = df['valence'] * df['danceability']
    print(f"Features engineered: {df.shape[1]} total columns")
    return df

def split_features_target(df, target='popularity'):
    X = df.drop(target, axis=1)
    y = df[target]
    return X, y
