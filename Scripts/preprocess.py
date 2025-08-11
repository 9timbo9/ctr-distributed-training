def load_data():
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    import torch
    from torch.utils.data import Dataset

    df = pd.read_csv("Data/fairjob.csv/criteo_fairness_dataset_2024-01-01_2024-05-20.csv")
    df = df[df["displayrandom"] == 1].copy()

    CAT_COLS = [f"cat{i}" for i in range(13)]
    NUM_COLS = [f"num{i}" for i in range(16, 51)]

    for c in CAT_COLS:
        df[c] = df[c].astype(str).fillna("UNK")
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    #data splitting, train/val/test
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    full_df = pd.concat([train_df, val_df, test_df], axis=0)

    label_encoders = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        le.fit(full_df[col])
        train_df[col] = le.transform(train_df[col])
        val_df[col]   = le.transform(val_df[col])
        test_df[col]  = le.transform(test_df[col])
        label_encoders[col] = le

    scaler = StandardScaler()
    train_df[NUM_COLS] = scaler.fit_transform(train_df[NUM_COLS])
    val_df[NUM_COLS]   = scaler.transform(val_df[NUM_COLS])
    test_df[NUM_COLS]  = scaler.transform(test_df[NUM_COLS])

    class FairJobDataset(Dataset):
        def __init__(self, X_cat, X_num, y):
            self.X_cat = torch.tensor(X_cat, dtype=torch.long)
            self.X_num = torch.tensor(X_num, dtype=torch.float32)
            self.y = torch.tensor(y, dtype=torch.float32)

        def __len__(self): return len(self.y)
        def __getitem__(self, idx): return self.X_cat[idx], self.X_num[idx], self.y[idx]

    def build_dataset(df_):
        return FairJobDataset(
            df_[CAT_COLS].values,
            df_[NUM_COLS].values,
            df_["click"].values
        )

    return (
        build_dataset(train_df),
        build_dataset(val_df),
        build_dataset(test_df),
        label_encoders,
        scaler,      
        CAT_COLS,    
        NUM_COLS     
    )
