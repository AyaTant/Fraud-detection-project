import pandas as pd
#import numpy as np
import sklearn
# metrics that will be used for evaluating model performance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, make_scorer, fbeta_score, mean_squared_error
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder
# models to train our model on (both linear tree and enesemble)
from sklearn.linear_model import lasso_path
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import lightgbm as lgb
import xgboost as xgb
import mlflow
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
# sampling techniques to fix the imbalance issue in the dataset

# first we will be testing with a few under sampling techniques
from imblearn.under_sampling import RandomUnderSampler
from imblearn.under_sampling import EditedNearestNeighbours
from imblearn.under_sampling import RepeatedEditedNearestNeighbours
from imblearn.under_sampling import AllKNN
from imblearn.under_sampling import InstanceHardnessThreshold
from imblearn.under_sampling import NearMiss
from imblearn.under_sampling import TomekLinks

# we will also be testing some over sampling techniques

from imblearn.over_sampling import RandomOverSampler
from imblearn.over_sampling import SMOTEN
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling import SMOTENC
from imblearn.over_sampling import ADASYN
from imblearn.over_sampling import KMeansSMOTE

# we will also be testing some ensemble sampling techniques which combine both undersampling and oversampling
from imblearn.combine import SMOTETomek
from imblearn.combine import SMOTEENN

# we will also be using class weights as another way of fixing the imbalance issue in our dataset
from sklearn.utils import class_weight

# testing multiple k fold cross validation techniques 
from sklearn.model_selection import KFold
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import RepeatedKFold
import openpyxl

import warnings
warnings.filterwarnings("ignore")

class DataPreparation:
    def __init__(self, df, low_freq_threshold=4, correlation_threshold=0.8):
        """
        Initializes the DataPreparation class with the dataframe and thresholds.

        Parameters:
        - df (pd.DataFrame): The input dataframe.
        - low_freq_threshold (float): The percentage threshold below which categories are grouped as 'Other'.
        - correlation_threshold (float): The correlation threshold above which features are considered correlated.
        """
        self.df = df.copy()
        self.low_freq_threshold = low_freq_threshold
        self.correlation_threshold = correlation_threshold
        self.categorical_columns = self.df.select_dtypes(include=['object']).columns.tolist()

    def check_nulls_and_duplicates(self):
        """Checks and reports null values and duplicate rows."""
        nulls = self.df.isnull().sum()
        duplicates = self.df.duplicated().sum()
        return {"null_values": nulls, "duplicates": duplicates}

    def group_low_frequency_categories(self):
        """Groups low-frequency categories into 'Other' based on specific rules."""
        for col in self.categorical_columns:
            percentages = self.df[col].value_counts(normalize=True) * 100
            low_freq_categories = percentages[percentages < self.low_freq_threshold].index.tolist()
            
            # Apply grouping only if the column has more than 2 unique values and more than one low-frequency category
            if len(percentages) > 2 and len(low_freq_categories) > 1:
                self.df[col] = self.df[col].replace(low_freq_categories, 'Other')

    def one_hot_encode(self):
        """Applies one-hot encoding to the categorical columns."""
        encoder = OneHotEncoder(sparse_output=False)
        one_hot_encoded = encoder.fit_transform(self.df[self.categorical_columns])
        one_hot_df = pd.DataFrame(one_hot_encoded, columns=encoder.get_feature_names_out(self.categorical_columns))
        self.df = pd.concat([self.df, one_hot_df], axis=1)
        self.df = self.df.drop(columns=self.categorical_columns)

    def find_correlated_features(self):
        """
        Finds pairs of highly correlated features in the dataframe.

        Returns:
        - list of tuples: A list of pairs of correlated features.
        """
        corr_matrix = self.df.corr().abs()
        mask = (corr_matrix >= self.correlation_threshold) & (corr_matrix < 1)
        correlated_features = [(i, j) for i in corr_matrix.columns for j in corr_matrix.columns if mask.loc[i, j]]
        return correlated_features

    def split_data(self, target, test_size=0.2, random_state=42):
        """
        Splits the dataframe into train and test sets.

        Parameters:
        - target (str): The target variable column name.
        - test_size (float): The proportion of the test set.
        - random_state (int): The random seed for reproducibility.

        Returns:
        - X_train, X_test, y_train, y_test: The split datasets.
        """
        X = self.df.drop(columns=[target])
        y = self.df[target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
        
        # Save splits to CSV
        X_train.to_csv('X_train.csv', index=False)
        X_test.to_csv('X_test.csv', index=False)
        y_train.to_csv('y_train.csv', index=False)
        y_test.to_csv('y_test.csv', index=False)

        return X_train, X_test, y_train, y_test

    def prepare_data(self, target):
        """
        Prepares the data by checking nulls/duplicates, grouping low-frequency categories, 
        encoding, finding correlations, and splitting the data.
        
        Parameters:
        - target (str): The target variable column name.
        
        Returns:
        - A dictionary containing the split datasets and correlated features.
        """
        nulls_duplicates_report = self.check_nulls_and_duplicates()
        self.group_low_frequency_categories()
        self.one_hot_encode()
        correlated_features = self.find_correlated_features()
        X_train, X_test, y_train, y_test = self.split_data(target)
        
        return {
            "nulls_duplicates_report": nulls_duplicates_report,
            "correlated_features": correlated_features,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test
        }

# Load your data
#data = pd.read_csv("data/Base.csv")

# Initialize the DataPreparation class
#data_prep = DataPreparation(data, low_freq_threshold=4, correlation_threshold=0.8)

# Prepare the data (replace 'fraud_bool' with your actual target column)
#result = data_prep.prepare_data(target='fraud_bool')

# Check correlated features and null/duplicate report
#print("Correlated features:", result["correlated_features"])
#print("Nulls and duplicates report:", result["nulls_duplicates_report"]
from sklearn.preprocessing import StandardScaler

class ModelTrainer:
    def __init__(self, X_train_path, y_train_path, X_test_path, y_test_path, sample_size_train=None, sample_size_test=None, test_size=0.2, random_state=42):
        # Load data
        self.X_train = pd.read_csv(X_train_path)  # Feature data
        self.y_train = pd.read_csv(y_train_path)  # Target data
        self.X_test = pd.read_csv(X_test_path)
        self.y_test = pd.read_csv(y_test_path)

        # If sample_size is provided, take a sample from both X_train, y_train, X_test, and y_test
        if sample_size_train and sample_size_test:
            # Sample the training data
            self.X_train, _, self.y_train, _ = train_test_split(self.X_train, self.y_train, train_size=sample_size_train, random_state=random_state)
            # Sample the test data
            self.X_test, _, self.y_test, _ = train_test_split(self.X_test, self.y_test, train_size=sample_size_test, random_state=random_state)


        # Ensure y_train and y_test are Series
        if isinstance(self.y_train, pd.DataFrame):
            self.y_train = self.y_train.squeeze()
        if isinstance(self.y_test, pd.DataFrame):
            self.y_test = self.y_test.squeeze()

        # Define models
        self.models = [
            (Lasso(), "Lasso"),
            (LinearRegression(), "LinearRegression"),
            (LogisticRegression(), "LogisticRegression"),
            (AdaBoostClassifier(), "AdaBoostClassifier"),
            (GradientBoostingClassifier(), "GradientBoostingClassifier"),
            (RandomForestClassifier(), "RandomForestClassifier"),
            (SVC(), "SVC"),
            (DecisionTreeClassifier(), "DecisionTreeClassifier"),
            (lgb.LGBMClassifier(), "LightGBM"),
            (xgb.XGBClassifier(), "XGBoost")
        ]

        # To store the results
        self.results = []

    def _fbeta_score(self, y_true, y_pred, beta=2):
        """
        Calculate the F-beta score (weighted).
        """
        return fbeta_score(y_true, y_pred, beta=beta, average='weighted')

    def train_and_log_model(self, model, model_name):
        with mlflow.start_run():
            # Log the model's name
            mlflow.log_param("model_name", model_name)

            # Train the model
            model.fit(self.X_train, self.y_train)

            # Make predictions
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(self.X_test)
                # Convert probabilities to class labels (binary classification)
                y_pred = (y_proba[:, 1] > 0.5).astype(int)  # For binary classification
            else:   
                y_pred = model.predict(self.X_test)
                y_proba = None

            # Store metrics
            model_metrics = {"model_name": model_name}

            # If regression, use RMSE
            if isinstance(model, (LinearRegression, Lasso)):
                mse = mean_squared_error(self.y_test, y_pred)
                rmse = mse ** 0.5
                mlflow.log_metric("RMSE", rmse)
                model_metrics["RMSE"] = rmse
            else:
                # For classification, calculate metrics
                accuracy = accuracy_score(self.y_test, y_pred)
                precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
                f2 = self._fbeta_score(self.y_test, y_pred, beta=2)

                # Compute rates
                tn, fp, fn, tp = confusion_matrix(self.y_test, y_pred).ravel()
                false_positive_rate = fp / (fp + tn) if (fp + tn) != 0 else 0
                false_negative_rate = fn / (fn + tp) if (fn + tp) != 0 else 0
                true_positive_rate = tp / (tp + fn) if (tp + fn) != 0 else 0
                true_negative_rate = tn / (tn + fp) if (tn + fp) != 0 else 0

                # Log classification metrics
                mlflow.log_metric("accuracy", accuracy)
                mlflow.log_metric("precision", precision)
                mlflow.log_metric("recall", recall)
                mlflow.log_metric("f1", f1)
                mlflow.log_metric("f2", f2)
                mlflow.log_metric("false_positive_rate", false_positive_rate)
                mlflow.log_metric("false_negative_rate", false_negative_rate)
                mlflow.log_metric("true_positive_rate", true_positive_rate)
                mlflow.log_metric("true_negative_rate", true_negative_rate)

                # Add classification metrics to model_metrics
                model_metrics.update({
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "f2": f2,
                    "false_positive_rate": false_positive_rate,
                    "false_negative_rate": false_negative_rate,
                    "true_positive_rate": true_positive_rate,
                    "true_negative_rate": true_negative_rate
                })

            # Log the model itself
            if isinstance(model, (lgb.sklearn.LGBMModel, xgb.sklearn.XGBModel)):
                mlflow.lightgbm.log_model(model, model_name)
            else:
                mlflow.sklearn.log_model(model, model_name)

            # Append metrics to results
            self.results.append(model_metrics)


    def train_all_models(self):
        """
        Train and log all models in the self.models list.
        """
        for model, model_name in self.models:
            self.train_and_log_model(model, model_name)
            #print(f"Results for {model_name}: {self.results[0]}")

    def save_results_to_excel(self, file_name="model_results.xlsx"):
        if len(self.results) > 0:
            results_df = pd.DataFrame(self.results)
            results_df.to_excel('model_results.xlsx', index=False)
            print("Results saved to model_results.xlsx")
        else:
            print("No results to save.")

# Example usage
if __name__ == "__main__":
    # Sample 1000 rows from the dataset for testing
    trainer = ModelTrainer(X_train_path="X_train.csv", y_train_path="y_train.csv", X_test_path="X_test.csv",y_test_path="y_test.csv",sample_size_train=None, sample_size_test=None)
    
    # Train all models
    trainer.train_all_models()

    # Save the results to an Excel file
    trainer.save_results_to_excel("model_results.xlsx")

class ModelTrainerWithBalance:
    def __init__(self, X_train_path, y_train_path, X_test_path, y_test_path, sample_size_train=None, sample_size_test=None, test_size=0.2, random_state=42):
        # Load data
        self.X_train = pd.read_csv(X_train_path)  # Feature data
        self.y_train = pd.read_csv(y_train_path)  # Target data
        self.X_test = pd.read_csv(X_test_path)
        self.y_test = pd.read_csv(y_test_path)

        # If sample_size is provided, take a sample from both X_train, y_train, X_test, and y_test
        if sample_size_train and sample_size_test:
            # Sample the training data
            self.X_train, _, self.y_train, _ = train_test_split(self.X_train, self.y_train, train_size=sample_size_train, random_state=random_state)
            # Sample the test data
            self.X_test, _, self.y_test, _ = train_test_split(self.X_test, self.y_test, train_size=sample_size_test, random_state=random_state)


        # Ensure y_train and y_test are Series
        if isinstance(self.y_train, pd.DataFrame):
            self.y_train = self.y_train.squeeze()
        if isinstance(self.y_test, pd.DataFrame):
            self.y_test = self.y_test.squeeze()

        # Define models
        self.models = [
            (Lasso(), "Lasso"),
            (LinearRegression(), "LinearRegression"),
            (LogisticRegression(), "LogisticRegression"),
            (AdaBoostClassifier(), "AdaBoostClassifier"),
            (GradientBoostingClassifier(), "GradientBoostingClassifier"),
            (RandomForestClassifier(), "RandomForestClassifier"),
            (SVC(), "SVC"),
            (DecisionTreeClassifier(), "DecisionTreeClassifier"),
            (lgb.LGBMClassifier(), "LightGBM"),
            (xgb.XGBClassifier(), "XGBoost")
        ]
        
        # define sampling techniques
        self.sampling_techniques = [
            # undersampling techniques
            (RandomUnderSampler, "Random under sampler"),
            (EditedNearestNeighbours, "Edited Nearest Neighbours"),
            (RepeatedEditedNearestNeighbours, "Repeated Edited Nearest Neighbours"),
            (AllKNN, "AllKNN"),
            (InstanceHardnessThreshold, "Instance Hardness Treshold"),
            (NearMiss, "Near Miss"),
            (TomekLinks, "Tomek Links"),
            # oversampling techniques
            (RandomOverSampler, "Random over sampling"),
            (SMOTE, "SMOTE"),
            (SMOTEN, "SMOTEN"),
            (ADASYN, "ADASYN"),
            (KMeansSMOTE, "K Means SMOTE"),
            # ensemble methods
            (SMOTETomek, "SMOTE Tomek"),
            (SMOTEENN, "SMOTEENN")
        ]

        # To store the results
        self.results = []

    def _fbeta_score(self, y_true, y_pred, beta=2):
        """
        Calculate the F-beta score (weighted).
        """
        return fbeta_score(y_true, y_pred, beta=beta, average='weighted')

    def train_and_log_model(self, model, model_name):
        with mlflow.start_run():
            # Log the model's name
            mlflow.log_param("model_name", model_name)

            # Train the model
            model.fit(self.X_train, self.y_train)

            # Make predictions
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(self.X_test)
                # Convert probabilities to class labels (binary classification)
                y_pred = (y_proba[:, 1] > 0.5).astype(int)  # For binary classification
            else:   
                y_pred = model.predict(self.X_test)
                y_proba = None

            # Store metrics
            model_metrics = {"model_name": model_name}

            # If regression, use RMSE
            if isinstance(model, (LinearRegression, Lasso)):
                mse = mean_squared_error(self.y_test, y_pred)
                rmse = mse ** 0.5
                mlflow.log_metric("RMSE", rmse)
                model_metrics["RMSE"] = rmse
            else:
                # For classification, calculate metrics
                accuracy = accuracy_score(self.y_test, y_pred)
                precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
                f2 = self._fbeta_score(self.y_test, y_pred, beta=2)

                # Compute rates
                tn, fp, fn, tp = confusion_matrix(self.y_test, y_pred).ravel()
                false_positive_rate = fp / (fp + tn) if (fp + tn) != 0 else 0
                false_negative_rate = fn / (fn + tp) if (fn + tp) != 0 else 0
                true_positive_rate = tp / (tp + fn) if (tp + fn) != 0 else 0
                true_negative_rate = tn / (tn + fp) if (tn + fp) != 0 else 0

                # Log classification metrics
                mlflow.log_metric("accuracy", accuracy)
                mlflow.log_metric("precision", precision)
                mlflow.log_metric("recall", recall)
                mlflow.log_metric("f1", f1)
                mlflow.log_metric("f2", f2)
                mlflow.log_metric("false_positive_rate", false_positive_rate)
                mlflow.log_metric("false_negative_rate", false_negative_rate)
                mlflow.log_metric("true_positive_rate", true_positive_rate)
                mlflow.log_metric("true_negative_rate", true_negative_rate)

                # Add classification metrics to model_metrics
                model_metrics.update({
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "f2": f2,
                    "false_positive_rate": false_positive_rate,
                    "false_negative_rate": false_negative_rate,
                    "true_positive_rate": true_positive_rate,
                    "true_negative_rate": true_negative_rate
                })

            # Log the model itself
            if isinstance(model, (lgb.sklearn.LGBMModel, xgb.sklearn.XGBModel)):
                mlflow.lightgbm.log_model(model, model_name)
            else:
                mlflow.sklearn.log_model(model, model_name)

            # Append metrics to results
            self.results.append(model_metrics)

# eps matplotlib

