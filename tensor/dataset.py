import pandas as pd 
import tensorflow  as tf
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy  as np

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

class RetailDataset:

    def __init__(self, csv_path, sequence_length = 7):
        df = pd.read_csv(csv_path)
        df["Date"] = pd.to_datetime(df["Date"])

        df = df.sort_values(
            ["Store ID", "Product ID", "Date"]
        )

        df["Year"] = df["Date"].dt.year
        df["Month"] = df["Date"].dt.month
        df["Day"] = df["Date"].dt.day
        df["Weekday"] = df["Date"].dt.weekday

        self.X = []
        self.y = []

        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_COLUMNS),
                ("bool", OneHotEncoder(drop="if_binary"), BOOLEAN_COLUMNS),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS)
            ]
        )

        feature_columns = (
            NUMERIC_COLUMNS +
            BOOLEAN_COLUMNS +
            CATEGORICAL_COLUMNS
        )
        X = self.preprocessor.fit_transform(df[feature_columns])

        if hasattr(X, "toarray"):
            X = X.toarray()

        processed = pd.DataFrame(X)
        processed["Units Sold"] = df[TARGET_COLUMN].values
        processed["Store"] = df["Store ID"].values
        processed["Product"] = df["Product ID"].values

        for _, group in processed.groupby(["Store", "Product"]):

            values = group.drop(
                columns=["Units Sold", "Store", "Product"]
            ).values

            targets = group["Units Sold"].values

            for i in range(len(group) - sequence_length):

                self.X.append(
                    values[i:i + sequence_length]
                )

                self.y.append(
                    targets[i + sequence_length]
                )

        self.X = np.array(self.X, dtype=np.float32)
        self.y = np.array(self.y, dtype=np.float32)

