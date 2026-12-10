import pandas as pd

from ai.core.notebook_preprocessor import NotebookPreprocessor


def test_transform_keeps_training_columns_for_unseen_dummy_category():
    train = pd.DataFrame(
        [
            {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "No",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 20.0,
            },
            {
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 12,
                "PhoneService": "No",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "One year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 50.0,
            },
        ]
    )
    unseen_category = train.iloc[[0]].copy()
    unseen_category["InternetService"] = "No"

    preprocessor = NotebookPreprocessor().fit(train)
    transformed = preprocessor.transform(unseen_category)

    assert transformed.shape == (1, len(preprocessor.get_feature_names_out()))
    assert "InternetService_No" not in preprocessor.get_feature_names_out()
