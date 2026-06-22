from src.feature_engineering import build_customer_features
from src.predict import predict_scores
from src.train import train_model


def test_prediction_output_range_between_zero_and_one(tmp_path, sample_orders, sample_customers):
    features = build_customer_features(sample_orders, sample_customers, add_segments=True)
    train_model(features, output_dir=tmp_path, log_mlflow=False, tune_hyperparameters=False)

    predictions = predict_scores(features.drop(columns=["churned"]), tmp_path / "churn_model.joblib")

    assert predictions["churn_score"].between(0, 1).all()
    assert len(predictions) == len(features)
