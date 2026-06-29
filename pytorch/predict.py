import pandas as pd
import torch

from model_manager import ModelManager

SEQUENCE_LENGTH = 2


def predict(csv_path):

    df = pd.read_csv(csv_path)

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values(
        ["Store ID", "Product ID", "Date"]
    )

    # Last 7 rows
    last_sequence = df.tail(SEQUENCE_LENGTH)

    preprocessor = ModelManager.load_preprocessor()

    feature_columns = [
        "Inventory Level",
        "Units Ordered",
        "Price",
        "Discount",
        "Competitor Pricing",
        "Year",
        "Month",
        "Day",
        "Weekday",
        "Holiday/Promotion",
        "Store ID",
        "Product ID",
        "Category",
        "Region",
        "Weather Condition",
        "Seasonality"
    ]

    last_sequence["Year"] = last_sequence["Date"].dt.year
    last_sequence["Month"] = last_sequence["Date"].dt.month
    last_sequence["Day"] = last_sequence["Date"].dt.day
    last_sequence["Weekday"] = last_sequence["Date"].dt.weekday

    X = preprocessor.transform(
        last_sequence[feature_columns]
    )

    X = torch.tensor(
        X,
        dtype=torch.float32
    )

    # Batch dimension
    X = X.unsqueeze(0)

    input_size = X.shape[2]

    model = ModelManager.load_model(input_size)

    model.eval()

    with torch.no_grad():
        prediction = model(X)

    return prediction.item()


if __name__ == "__main__":

    units = predict("data/retail_store_inventory.csv")

    print(f"Forecast Units Sold: {units:.2f}")