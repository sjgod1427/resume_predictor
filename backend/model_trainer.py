"""
Model training script for Resume Category Predictor.
Uses SMOTE for handling class imbalance and trains a model with probability outputs.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import re
import os


def clean_resume(text: str) -> str:
    """Clean resume text."""
    clean_text = re.sub(r'http\S+\s?', ' ', text)
    clean_text = re.sub(r'RT|cc', ' ', clean_text)
    clean_text = re.sub(r'#\S+\s?', ' ', clean_text)
    clean_text = re.sub(r'@\S+', ' ', clean_text)
    clean_text = re.sub(r'[%s]' % re.escape(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', clean_text)
    clean_text = re.sub(r'[^\x00-\x7f]', ' ', clean_text)
    clean_text = re.sub(r'\s+', ' ', clean_text)
    return clean_text.strip()


def train_model(data_path: str, output_dir: str = "models"):
    """Train the resume classification model with SMOTE and probability calibration."""

    print("Loading dataset...")
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")

    # Clean resumes
    print("Cleaning resumes...")
    df['Resume_Clean'] = df['Resume'].apply(clean_resume)

    # Encode labels
    print("Encoding labels...")
    label_encoder = LabelEncoder()
    label_encoder.fit(df['Category'])
    y = label_encoder.transform(df['Category'])

    # Create category mapping for reference
    categories = list(label_encoder.classes_)
    print(f"Categories ({len(categories)}): {categories}")

    # TF-IDF Vectorization
    print("Vectorizing text...")
    tfidf = TfidfVectorizer(
        stop_words='english',
        max_features=5000,
        ngram_range=(1, 2)
    )
    X = tfidf.fit_transform(df['Resume_Clean'])
    print(f"Feature matrix shape: {X.shape}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Apply SMOTE to training data
    print("Applying SMOTE for class balancing...")
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_dense = X_train.toarray()
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_dense, y_train)
    print(f"Training data shape after SMOTE: {X_train_balanced.shape}")

    # Train SVC with probability calibration
    print("Training calibrated SVC model...")
    base_svc = SVC(kernel='linear', C=1.0, random_state=42)
    calibrated_svc = CalibratedClassifierCV(base_svc, cv=3, method='sigmoid')
    calibrated_svc.fit(X_train_balanced, y_train_balanced)

    # Evaluate
    X_test_dense = X_test.toarray()
    y_pred = calibrated_svc.predict(X_test_dense)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=categories))

    # Save models
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nSaving models to {output_dir}/...")
    joblib.dump(tfidf, os.path.join(output_dir, 'tfidf.joblib'))
    joblib.dump(calibrated_svc, os.path.join(output_dir, 'classifier.joblib'))
    joblib.dump(label_encoder, os.path.join(output_dir, 'label_encoder.joblib'))
    joblib.dump(categories, os.path.join(output_dir, 'categories.joblib'))

    print("Training complete!")

    return {
        "accuracy": accuracy,
        "categories": categories,
        "num_samples": len(df),
        "num_features": X.shape[1]
    }


if __name__ == "__main__":
    # Path to the dataset
    data_path = "../UpdatedResumeDataSet.csv"

    # Train and save model
    results = train_model(data_path)
    print(f"\nResults: {results}")
