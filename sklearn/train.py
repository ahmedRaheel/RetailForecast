import pandas as pd
import os
import joblib 
from sklearn.model_selection  import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor

NUMERIC_COLUMNS = [
    "Inventory Level",
    "Units Ordered",
    "Price",
    "Discount",
    "Competitor Pricing",
    "lag_1",
    "lag_2",
    "lag_7",
    "rolling_mean_7",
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

def load_prepare_data(csv_path: str):
    df = pd.read_csv(csv_path)

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values(
        ["Store ID", "Product ID", "Date"]
    )
    
    # Previous sales for same store + product

    df["lag_1"] = (
        df.groupby(["Store ID", "Product ID"])["Units Sold"]
        .shift(1)
    )
    df["lag_2"] = (
        df.groupby(["Store ID", "Product ID"])["Units Sold"]
        .shift(2)
    )

    df["lag_7"] = (
        df.groupby(["Store ID", "Product ID"])["Units Sold"]
        .shift(7)
    )

    # Previous 7-day average, without using today's value
    df["rolling_mean_7"] = (
        df.groupby(["Store ID", "Product ID"])["Units Sold"]
        .transform(lambda x: x.shift(1).rolling(7).mean())
    )

    # Date features
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["Weekday"] = df["Date"].dt.weekday

    # Remove rows where lag values are missing
    df = df.dropna()

    return df

def train():
    df = load_prepare_data("data/retail_store_inventory.csv")

    X = df[NUMERIC_COLUMNS + BOOLEAN_COLUMNS + CATEGORICAL_COLUMNS]
    y = df[TARGET_COLUMN]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLUMNS),
            ("bool", OneHotEncoder(drop="if_binary"), BOOLEAN_COLUMNS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS)
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            ))
        ]
    )

    # Time-based split, no shuffle
    split_index = int(len(X) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"MAE: {mae:.2f}")
    print(f"R² : {r2:.4f}")

    joblib.dump(model, "models/sklearn_retail_forecast_model.pkl")

    print("Model saved: models/sklearn_retail_forecast_model.pkl")

if __name__ == "__main__":
    train()