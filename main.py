"""
Freefall Data Analysis and Regression Modeling
Author: Bo Bryan-Low
Description: This script cleans experimental freefall data, performs exploratory data analysis
(EDA), visualizes correlations, and fits both Multiple Linear Regression and 
Stochastic Gradient Descent (SGD) models to predict the time of fall.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# --- Configuration Constants ---
FILENAME = 'freefalldata.csv'

VARIABLES = [
    'material', 'density', 'radius', 'mass',
    'temperature', 'pressure', 'height', 'time'
]

NUMERIC_COLS = [
    'density', 'radius', 'mass', 'temperature', 
    'pressure', 'height', 'time'
]

VALID_MATERIALS = [
    'iron', 'titanium', 'silicon_carbide', 'zinc_oxide',
    'silica', 'polycarbonate', 'magnesium'
]

UNITS = {
    'density': 'kg/m^3', 'radius': 'm', 'mass': 'kg', 
    'temperature': 'K', 'pressure': 'Pa', 'height': 'm', 'time': 's'
}


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """Reads the CSV, enforces data types, and filters out invalid rows."""
    df = pd.read_csv(filepath, comment='#', names=VARIABLES, on_bad_lines='skip')
    
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    df_clean = df.dropna()
    
    # Filter for valid materials and physical constraints (values must be > 0)
    df_clean = df_clean[ 
        (df_clean['material'].isin(VALID_MATERIALS)) & 
        (df_clean['density'] > 0) &
        (df_clean['radius'] > 0) &
        (df_clean['mass'] > 0) &
        (df_clean['temperature'] > 0) &
        (df_clean['pressure'] > 0) &
        (df_clean['height'] >= 0) &
        (df_clean['time'] > 0)
    ]
    
    return df_clean


def print_data_statistics(data: pd.DataFrame):
    """Calculates and prints summary statistics for all numeric features."""
    print("\n--- Data Statistics ---")
    for col in NUMERIC_COLS:
        col_min = data[col].min()
        col_max = data[col].max()
        col_mean = data[col].mean()
        col_std = data[col].std()
        
        print(f"Feature: {col}")
        print(f"  Min:  {col_min:.4f} {UNITS[col]}")
        print(f"  Max:  {col_max:.4f} {UNITS[col]}")
        print(f"  Mean: {col_mean:.4f} {UNITS[col]}")
        print(f"  Std:  {col_std:.4f} {UNITS[col]}")
        print("-" * 20)


def plot_height_vs_time_by_material(data: pd.DataFrame):
    """Generates scatter plots of height vs. time grouped by material and radius."""
    materials = data['material'].unique()

    for mat in materials:
        mat_data = data[data['material'] == mat]
        plt.figure(figsize=(10, 5))
        
        radii = np.sort(mat_data['radius'].unique())
        
        for r in radii:
            subset = mat_data[mat_data['radius'] == r]
            plt.scatter(subset['height'], subset['time'], label=f'radius {r:.3f}m', s=8)

        plt.xlabel('Drop height (m)')
        plt.ylabel('Time of fall (s)')
        plt.title(f'Material type: {mat}')
        plt.legend(loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.show()


def plot_correlation_matrix(data: pd.DataFrame):
    """Plots a Pearson correlation matrix for the numeric data."""
    numeric_data = data.drop(columns=['material'])
    corr_matrix = numeric_data.corr()

    plt.figure(figsize=(10, 8))
    plt.imshow(corr_matrix, cmap='cool', interpolation='none', vmin=-1, vmax=1)
    plt.colorbar(label='Correlation Coefficient')
    
    # Configure axes labels
    cols = corr_matrix.columns
    plt.xticks(range(len(cols)), cols, rotation=45)
    plt.yticks(range(len(cols)), cols)

    # Annotate matrix with correlation values
    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr_matrix.iloc[i, j]
            plt.text(j, i, f'{val:.2f}', ha='center', va='center', color='black')

    plt.title('Pearson Correlation Matrix')
    plt.tight_layout()
    plt.show()


def perform_linear_regression(X: pd.DataFrame, y: pd.Series) -> LinearRegression:
    """Fits a multiple linear regression model and prints the coefficients."""
    print("\n--- Multiple Linear Regression ---")
    model = LinearRegression()
    model.fit(X, y)

    print("Model Coefficients (Beta values):")
    print(f"Intercept (Beta_0): {model.intercept_:.4e}")
    for feature, coef in zip(X.columns, model.coef_):
        print(f"{feature}: {coef:.4e}")
        
    return model


def plot_regression_fit(data: pd.DataFrame, model: LinearRegression, target_material: str = 'silicon_carbide'):
    """Plots actual data against model predictions for a specific material."""
    mat_data = data[data['material'] == target_material]
    unique_radii = np.sort(mat_data['radius'].unique())

    # Extract coefficients 
    beta_0 = model.intercept_
    b_density, b_radius, b_mass, b_temp, b_pressure, b_height = model.coef_

    for r in unique_radii:
        plt.figure(figsize=(10, 5))
        subset = mat_data[mat_data['radius'] == r]
        
        # Plot actual data
        plt.scatter(subset['height'], subset['time'], label=f'radius {r:.3f}m', s=10, color='blue')
        
        # Plot predicted data from model
        subset_X = subset.drop(columns=['material', 'time'])
        t_predicted = model.predict(subset_X)
        plt.scatter(subset['height'], t_predicted, label=f'radius {r:.3f}m fit', s=10, color='red')
        
        # Plot theoretical line using mean values of other parameters
        mean_density = subset['density'].mean()
        mean_mass = subset['mass'].mean()
        mean_temp = subset['temperature'].mean()
        mean_pressure = subset['pressure'].mean()
        h_vals = np.array([subset['height'].min(), subset['height'].max()])
        
        t_vals = (beta_0 + 
                  b_density * mean_density + 
                  b_radius * r + 
                  b_mass * mean_mass + 
                  b_temp * mean_temp +
                  b_pressure * mean_pressure + 
                  b_height * h_vals)
        
        plt.plot(h_vals, t_vals, color='black', label=f'radius {r:.3f}m fit using means')

        plt.xlabel('Drop Height (m)')
        plt.ylabel('Time of Fall (s)')
        plt.title(f'Material type: {target_material}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()


def evaluate_model_residuals(X: pd.DataFrame, y: pd.Series):
    """Splits data, fits a model, evaluates R^2, and plots test residuals."""
    print("\n--- Model Evaluation & Residuals ---")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=50)

    model_split = LinearRegression()
    model_split.fit(X_train, y_train)

    y_train_pred = model_split.predict(X_train)
    y_test_pred = model_split.predict(X_test)

    r2_train = r2_score(y_train, y_train_pred)
    r2_test = r2_score(y_test, y_test_pred)

    print(f"Linear Regression R^2 Score (Training Set): {r2_train:.5f}")
    print(f"Linear Regression R^2 Score (Test Set):     {r2_test:.5f}")

    residuals_test = y_test - y_test_pred

    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, residuals_test, alpha=0.5)
    plt.xlabel('Measured Time (s)')
    plt.ylabel('Residuals (s) [Actual - Predicted]')
    plt.title('Residuals of Test Set')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    return X_train, X_test, y_train, y_test, r2_test


def perform_sgd_regression(X_train: pd.DataFrame, X_test: pd.DataFrame, 
                           y_train: pd.Series, y_test: pd.Series, lr_r2_test: float):
    """Fits and compares standard, scaled, and Huber Loss SGD regressors."""
    print("\n--- Stochastic Gradient Descent (SGD) ---")
    
    # Unscaled SGD
    sgd_unscaled = SGDRegressor(max_iter=1000, tol=1e-3, random_state=50)
    sgd_unscaled.fit(X_train, y_train)
    r2_unscaled = sgd_unscaled.score(X_test, y_test)
    print(f"R^2 Score (Unscaled SGD): {r2_unscaled:.5f}")

    # Scaled SGD
    model_scaled = make_pipeline(StandardScaler(), SGDRegressor(max_iter=1000, tol=1e-3, random_state=50))
    model_scaled.fit(X_train, y_train)
    r2_scaled = model_scaled.score(X_test, y_test)
    print(f"R^2 Score (Scaled SGD):   {r2_scaled:.5f}")

    # Comparison
    print("\nModel Comparison:")
    print(f"Linear Regression R^2: {lr_r2_test:.5f}")
    print(f"Scaled SGD R^2:        {r2_scaled:.5f}")

    # Huber Loss SGD
    model_huber = make_pipeline(
        StandardScaler(), 
        SGDRegressor(loss='huber', max_iter=1000, tol=1e-3, random_state=50)
    )
    model_huber.fit(X_train, y_train)
    r2_huber = model_huber.score(X_test, y_test)
    print(f"R^2 Score (Huber Loss):  {r2_huber:.5f}")


def main():
    """Main execution block."""
    # 1. Load and clean data
    data = load_and_clean_data(FILENAME)
    
    # 2. Exploratory Data Analysis (EDA)
    print_data_statistics(data)
    plot_height_vs_time_by_material(data)
    plot_correlation_matrix(data)
    
    # 3. Multiple Linear Regression setup
    X = data.drop(columns=['material', 'time'])
    y = data['time']
    
    # Fit base model and plot
    lr_model = perform_linear_regression(X, y)
    plot_regression_fit(data, lr_model, target_material='silicon_carbide')
    
    # Evaluate residuals on split data
    X_train, X_test, y_train, y_test, lr_r2_test = evaluate_model_residuals(X, y)
    
    # 4. SGD Regression
    perform_sgd_regression(X_train, X_test, y_train, y_test, lr_r2_test)


if __name__ == "__main__":
    main()
