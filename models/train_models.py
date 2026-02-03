import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import joblib
import numpy as np
from config import Config
from .c45 import DecisionTree

def train_models():
    Config.ensure_dirs()
    
    try:
        # Load and prepare data
        df = pd.read_csv('data/loan_data.csv')
        
        # Ensure we have both classes
        if 'Approved' not in df['loan_status'].values:
            df = pd.concat([df, df.iloc[:1].assign(loan_status='Approved')], ignore_index=True)
        if 'Rejected' not in df['loan_status'].values:
            df = pd.concat([df, df.iloc[:1].assign(loan_status='Rejected')], ignore_index=True)
        
        # Convert and encode
        df['education'] = df['education'].map({' Graduate': 1, ' Not Graduate': 0})
        df['self_employed'] = df['self_employed'].map({' Yes': 1, ' No': 0})
        df['loan_status'] = df['loan_status'].map({' Approved': 1, ' Rejected': 0})
        
        X = df.drop(['loan_id', 'loan_status'], axis=1)
        print(X)
        print(pd.isnull(X).sum())
        y = df['loan_status']
        
        # Train C4.5
        clf = DecisionTree(max_depth=5, min_samples_split=5)
        clf.fit(X.values, y.values)
        joblib.dump(clf, Config.C45_MODEL_PATH)
        
        # Train Clustering
        cluster = AgglomerativeClustering(n_clusters=2)
        cluster.fit(X)  
        joblib.dump(cluster, Config.CLUSTER_MODEL_PATH)
        
        # Train Regression (only on approved)
        X_reg = X[y == 1]
        if len(X_reg) >= 3:  # Need minimum 3 samples
            y_reg = df[y == 1]['loan_amount']
            poly = PolynomialFeatures(degree=2)
            X_poly = poly.fit_transform(X_reg)
            regressor = LinearRegression()
            regressor.fit(X_poly, y_reg)
            joblib.dump((regressor, poly), Config.REGRESSOR_MODEL_PATH)
            print("Regression model trained")
        else:
            print("Insufficient approved loans for regression")
        
        print("All models trained successfully!")
        
    except Exception as e:
        print(f"Error in training: {e}")

if __name__ == '__main__':
    train_models()