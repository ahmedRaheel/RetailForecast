import pandas as pd 
import joblib

def predict(
        inventory_level,
        units_ordered,
        price,
        discount,
        competitor_pricing,
        lag_1,
        lag_2,
        lag_7,
        rolling_mean_7,
        year,
        month,
        day,
        weekday,
        holiday_promotion,
        store_id,
        product_id,
        category,
        region,
        weather_condition,
        seasonality
):
    model = joblib.load("models/sklearn_retail_forecast_model.pkl")
    sale_prediction =  pd.DataFrame([
        {
            "Inventory Level": inventory_level,
            "Units Ordered": units_ordered,
            "Price": price,
            "Discount": discount,
            "Competitor Pricing": competitor_pricing,
            "lag_1": lag_1,
            "lag_2": lag_2,
            "lag_7": lag_7,
            "rolling_mean_7": rolling_mean_7,
            "Year": year,
            "Month": month,
            "Day": day,
            "Weekday": weekday,
            "Holiday/Promotion": holiday_promotion,
            "Store ID": store_id,
            "Product ID": product_id,
            "Category": category,
            "Region": region,
            "Weather Condition": weather_condition,
            "Seasonality": seasonality
        }
    ])

    prediction = model.predict(sale_prediction)
    return prediction[0]

if __name__ == "__main__":
   next_day_predicton = predict(
       231,
       55,
       50.30,
       3,
       29.69,
       100,
       200,
       400,
       123,
       2026,
       6,
       29,
       5,
       1,
       "S001",
       "P0001",
       "Groceries",
       "North",
       "Rainy",
       "Spring"
    )
   
   print(f"Forecasted Units Sold: {next_day_predicton:.2f}")
    