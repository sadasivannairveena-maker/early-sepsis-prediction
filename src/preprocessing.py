
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class NonInformativeFeatureFilter(
    BaseEstimator, TransformerMixin
):

    def fit(self, X, y=None):

        X = pd.DataFrame(X)

        unique_counts = X.nunique(dropna=False)

        self.selected_columns_ = (
            unique_counts[unique_counts > 1]
            .index.tolist()
        )

        if not self.selected_columns_:
            raise ValueError("No informative features")

        return self

    def transform(self, X):

        check_is_fitted(self, "selected_columns_")

        X = pd.DataFrame(X)

        return X.loc[:, self.selected_columns_]
