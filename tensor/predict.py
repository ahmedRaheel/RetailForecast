import pandas as pd

from model_manager import ModelManager

SEQUENCE_LENGTH = 7
history = [
    {
        "Date": "2022-01-01",
        "Store ID": "S001",
        "Product ID": "P0001",
        "Category": "Groceries",
        "Region": "North",
        "Inventory Level": 231,
        "Units Sold": 127,
        "Units Ordered": 55,
        "Price": 33.5,
        "Discount": 20,
        "Weather Condition": "Rainy",
        "Holiday/Promotion": 0,
        "Competitor Pricing": 29.69,
        "Seasonality": "Autumn"
    },
    # day 2
    # day 3
    # ...
    # day 7
]

def predict(history: list):
    if len(history) != SEQUENCE_LENGTH:
        raise ValueError(f"history must contain exactly {SEQUENCE_LENGTH} records.")

    df = pd.DataFrame(history)

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values("Date")

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["Weekday"] = df["Date"].dt.weekday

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

    preprocessor = ModelManager.load_preprocessor()

    X = preprocessor.transform(df[feature_columns])   


    X = preprocessor.transform(df[feature_columns])
    if hasattr(X, "toarray"):
        X = X.toarray()
        
    input_size = X.shape[1]

    X = X.reshape(
        1,
        SEQUENCE_LENGTH,
        input_size
    )

    model = ModelManager.load_model()

    prediction = model.predict(X, verbose=0)

    return prediction[0][0]


if __name__ == "__main__":
    history = [
        {
            "Date": "2022-01-01",
            "Store ID": "S001",
            "Product ID": "P0001",
            "Category": "Groceries",
            "Region": "North",
            "Inventory Level": 231,
            "Units Sold": 127,
            "Units Ordered": 55,
            "Price": 33.5,
            "Discount": 20,
            "Weather Condition": "Rainy",
            "Holiday/Promotion": 0,
            "Competitor Pricing": 29.69,
            "Seasonality": "Autumn"
        },
        {
            "Date": "2022-01-02",
            "Store ID": "S001",
            "Product ID": "P0001",
            "Category": "Groceries",
            "Region": "North",
            "Inventory Level": 220,
            "Units Sold": 130,
            "Units Ordered": 58,
            "Price": 33.5,
            "Discount": 20,
            "Weather Condition": "Rainy",
            "Holiday/Promotion": 0,
            "Competitor Pricing": 29.80,
            "Seasonality": "Autumn"
        },
        {
            "Date": "2022-01-03",
            "Store ID": "S001",
            "Product ID": "P0001",
            "Category": "Groceries",
            "Region": "North",
            "Inventory Level": 214,
            "Units Sold": 136,
            "Units Ordered": 60,
            "Price": 34.0,
            "Discount": 15,
            "Weather Condition": "Cloudy",
            "Holiday/Promotion": 0,
            "Competitor Pricing": 30.10,
            "Seasonality": "Autumn"
        },
        {
            "Date": "2022-01-04",
            "Store ID": "S001",
            "Product ID": "P0001",
            "Category": "Groceries",
            "Region": "North",
            "Inventory Level": 205,
            "Units Sold": 140,
            "Units Ordered": 65,
            "Price": 34.0,
            "Discount": 15,
            "Weather Condition": "Sunny",
            "Holiday/Promotion": 1,
            "Competitor Pricing": 30.00,
            "Seasonality": "Autumn"
        },
        {
            "Date": "2022-01-05",
            "Store ID": "S001",
            "Product ID": "P0001",
            "Category": "Groceries",
            "Region": "North",
            "Inventory Level": 198,
            "Units Sold": 145,
            "Units Ordered": 62,
            "Price": 34.5,
            "Discount": 10,
            "Weather Condition": "Sunny",
            "Holiday/Promotion": 0,
            "Competitor Pricing": 30.20,
            "Seasonality": "Autumn"
        },
        {
            "Date": "2022-01-06",
            "Store ID": "S001",
            "Product ID": "P0001",
            "Category": "Groceries",
            "Region": "North",
            "Inventory Level": 190,
            "Units Sold": 150,
            "Units Ordered": 64,
            "Price": 34.5,
            "Discount": 10,
            "Weather Condition": "Rainy",
            "Holiday/Promotion": 0,
            "Competitor Pricing": 30.50,
            "Seasonality": "Autumn"
        },
        {
            "Date": "2022-01-07",
            "Store ID": "S001",
            "Product ID": "P0001",
            "Category": "Groceries",
            "Region": "North",
            "Inventory Level": 184,
            "Units Sold": 155,
            "Units Ordered": 66,
            "Price": 35.0,
            "Discount": 10,
            "Weather Condition": "Cloudy",
            "Holiday/Promotion": 0,
            "Competitor Pricing": 31.00,
            "Seasonality": "Autumn"
        }
    ]

    forecast = predict(history)

    print(f"Forecasted Units Sold: {forecast:.2f}")