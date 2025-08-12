import joblib
import os
import pandas as pd

def model_fn(model_dir):
    """Load model from the model_dir."""
    model = joblib.load(os.path.join(model_dir, "model.joblib"))
    return model

def input_fn(request_body, request_content_type):
    """Parse incoming request."""
    if request_content_type == 'text/csv':
        # Convert CSV string to pandas DataFrame
        df = pd.read_csv(pd.compat.StringIO(request_body), header=None)
        return df
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data, model):
    """Make prediction."""
    prediction = model.predict(input_data)
    return prediction

def output_fn(prediction, content_type):
    """Format prediction output."""
    if content_type == "application/json":
        return {"predictions": prediction.tolist()}
    elif content_type == "text/csv":
        return ",".join(map(str, prediction.tolist()))
    else:
        raise ValueError(f"Unsupported content type: {content_type}")
