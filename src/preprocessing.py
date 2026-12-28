
import pandas as pd
import joblib


# Load saved feature columns
FEATURE_COLUMNS_PATH = "models/feature_columns.pkl"


def preprocess_input(input_data):
    """
    Preprocess user input for Flight Fare Prediction.
    """

    data = input_data.copy()

    # 1. Extract journey date
    data["Journey_day"] = pd.to_datetime(
        data["Date_of_Journey"], format="%d/%m/%Y"
    ).dt.day

    data["Journey_month"] = pd.to_datetime(
        data["Date_of_Journey"], format="%d/%m/%Y"
    ).dt.month

    data.drop(["Date_of_Journey"], axis=1, inplace=True)

    # 2. Extract departure time
    data["Dep_hour"] = pd.to_datetime(data["Dep_Time"]).dt.hour
    data["Dep_min"] = pd.to_datetime(data["Dep_Time"]).dt.minute

    data.drop(["Dep_Time"], axis=1, inplace=True)

    # 3. Extract arrival time
    data["Arrival_hour"] = pd.to_datetime(data["Arrival_Time"]).dt.hour
    data["Arrival_min"] = pd.to_datetime(data["Arrival_Time"]).dt.minute

    data.drop(["Arrival_Time"], axis=1, inplace=True)

    # 4. Process duration
    duration = data["Duration"].astype(str).str.strip()

    duration = duration.apply(
        lambda x: x + " 0m" if "h" in x and "m" not in x
        else ("0h " + x if "h" not in x else x)
    )

    data["Duration_hours"] = duration.apply(
        lambda x: int(x.split("h")[0])
    )

    data["Duration_mins"] = duration.apply(
        lambda x: int(x.split("h")[1].replace("m", "").strip())
    )

    data.drop(["Duration"], axis=1, inplace=True)

    # 5. Encode total stops
    stops_mapping = {
        "non-stop": 0,
        "1 stop": 1,
        "2 stops": 2,
        "3 stops": 3,
        "4 stops": 4
    }

    data["Total_Stops"] = data["Total_Stops"].map(stops_mapping)

    # 6. Drop unused columns
    data.drop(["Route"], axis=1, inplace=True,errors="ignore")

    # 7. One-hot encoding
    data = pd.get_dummies(
        data,
        columns=["Airline", "Source", "Destination"],
        drop_first=True
    )

    # 8. Align columns with training data
    feature_columns = joblib.load(FEATURE_COLUMNS_PATH)

    data = data.reindex(columns=feature_columns, fill_value=0)

    return data
