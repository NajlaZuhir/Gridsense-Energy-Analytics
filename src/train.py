"""3) Training and validation of XGBoost models"""
import os
import pandas as pd
from xgboost import XGBRegressor

def train_xgboost(X_train, y_train):
    # Initialize XGBoost
    xgb_model_client = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )
    # Train on training data only
    xgb_model_client.fit(X_train, y_train)

    return xgb_model_client

def save_model(xgb_model, meter_id=None, model_name=None):
    os.makedirs("models", exist_ok=True)

    if model_name is not None:
        model_path = os.path.join("models", model_name)
    elif meter_id is not None:
        model_path = os.path.join("models", f"{meter_id}_xgboost.json")
    else:
        raise ValueError("Provide meter_id or model_name.")

    xgb_model.save_model(model_path)

    print(f"Model saved to {model_path}")


def train_validation_and_final_models(
    X_train,
    y_train,
    X_val,
    y_val,
):
    validation_model = train_xgboost(X_train, y_train)
    val_predictions = validation_model.predict(X_val)

    X_train_final = pd.concat(
        [X_train, X_val],
        ignore_index=True,
    )
    y_train_final = pd.concat(
        [y_train, y_val],
        ignore_index=True,
    )
    final_model = train_xgboost(
        X_train_final,
        y_train_final,
    )

    return validation_model, val_predictions, final_model
