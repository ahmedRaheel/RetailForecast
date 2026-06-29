import pandas as pd
import torch

from torch.utils.data import Dataset
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_COLUMNS = [
    "Inventory Level",
    "Units Ordered",
    "Price",
    "Discount",
    "Competitor Pricing",
    "Year",
    "Month",
    "Day",
    "Weekday"
]

BOOLEAN_COLUMNS = [
    "Holiday/Promotion"
]

CATEGORICAL_COLUMNS = [
    "Store ID",
    "Product ID",
    "Category",
    "Region",
    "Weather Condition",
    "Seasonality"
]

TARGET_COLUMN = "Units Sold"


class RetailForecastDataset(Dataset):

    def __init__(self, csv_path, sequence_length=7):
        super().__init__()

        self.sequence_length = sequence_length

        df = self.load_prepare_data(csv_path)

        self.X = []
        self.y = []

        feature_columns = NUMERIC_COLUMNS + BOOLEAN_COLUMNS + CATEGORICAL_COLUMNS

        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_COLUMNS),
                ("bool", OneHotEncoder(drop="if_binary", sparse_output=False), BOOLEAN_COLUMNS),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLUMNS)
            ]
        )

        X_processed = self.preprocessor.fit_transform(df[feature_columns])

        processed_df = pd.DataFrame(X_processed)

        processed_df["Units Sold"] = df[TARGET_COLUMN].values
        processed_df["Store ID Raw"] = df["Store ID"].values
        processed_df["Product ID Raw"] = df["Product ID"].values

        for _, group in processed_df.groupby(["Store ID Raw", "Product ID Raw"]):
            group = group.drop(columns=["Store ID Raw", "Product ID Raw"])

            values = group.drop(columns=["Units Sold"]).values
            targets = group["Units Sold"].values

            for i in range(len(group) - sequence_length):
                self.X.append(values[i:i + sequence_length])
                self.y.append(targets[i + sequence_length])

        if len(self.X) == 0:
            raise ValueError(
                "No sequences were created. Each Store ID + Product ID group must have more rows than sequence_length."
            )

        self.X = torch.tensor(self.X, dtype=torch.float32)

        self.y = torch.tensor(
            self.y,
            dtype=torch.float32
        ).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]

    def load_prepare_data(self, csv_path: str):
        df = pd.read_csv(csv_path)

        df["Date"] = pd.to_datetime(df["Date"])

        df = df.sort_values(
            ["Store ID", "Product ID", "Date"]
        )

        df["Year"] = df["Date"].dt.year
        df["Month"] = df["Date"].dt.month
        df["Day"] = df["Date"].dt.day
        df["Weekday"] = df["Date"].dt.weekday

        return df