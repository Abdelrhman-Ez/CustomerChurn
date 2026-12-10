import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted


BINARY_COLUMNS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
DUMMY_COLUMNS = [
    "gender",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]


class NotebookPreprocessor(BaseEstimator, TransformerMixin):
    """Reproduces the notebook-compatible encoding and binarization steps."""

    def fit(self, X: pd.DataFrame, y=None):
        self.label_encoders_ = {}
        for column in BINARY_COLUMNS:
            encoder = LabelEncoder()
            encoder.fit(X[column].astype(str))
            self.label_encoders_[column] = encoder

        encoded = self._encode_binary_columns(X)
        self.feature_names_out_ = np.asarray(
            pd.get_dummies(encoded, columns=DUMMY_COLUMNS, dtype=int).columns,
            dtype=object,
        )
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, ["label_encoders_", "feature_names_out_"])
        encoded = self._encode_binary_columns(X)
        dummies = pd.get_dummies(encoded, columns=DUMMY_COLUMNS, dtype=int)
        return dummies.reindex(columns=self.feature_names_out_, fill_value=0).to_numpy()

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "feature_names_out_")
        return self.feature_names_out_.copy()

    def _encode_binary_columns(self, X: pd.DataFrame) -> pd.DataFrame:
        encoded = X.copy()
        for column, encoder in self.label_encoders_.items():
            encoded[column] = encoder.transform(encoded[column].astype(str))
        return encoded
