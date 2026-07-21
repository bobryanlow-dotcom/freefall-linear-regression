# freefall-linear-regression
Linear regression analysis of objects freefall data. Looking into multiple linear regression, stochastic gradient descent, residuals and Pearson correlation matrices. 

# Freefall Regression Analysis

This repository contains a Python-based analysis of experimental freefall data. The project cleans raw material drop data, performs exploratory data analysis (EDA), and applies multiple machine learning models (Multiple Linear Regression and Stochastic Gradient Descent) to predict the time of fall based on physical parameters.

## Usage

Ensure that `freefalldata.csv` is in the same directory as the script. Run the script from your terminal:

`python freefall-linear-regression.py`

The script will output data statistics, print model coefficients, and display several plots.

## Results & Visualizations

The analysis evaluates how variables like density, radius, and mass impact the time of fall. 

### Freefall Data
*These graphs simply show how drop time relates to the drop height of each material and radius.*
![Freefall Data](images/freefall_data.png)

### Correlation Matrix
*The Pearson Correlation Matrix shows the relationships between all continuous variables in the dataset.*
![Correlation Matrix](images/Pearson_corr_matrix.png)

### Model Fit (Silicon Carbide)
*Comparison of actual measured drop times versus predicted drop times using Multiple Linear Regression.*
![Silicon Carbide Regression Fit](images/silicon_carbide.png)

### Residuals Plot
*Graph displaying the residuals as a function of time*
![Residuals](images/Residuals_freefall.png)

### Model Performance
The models achieved the following performance metrics:
--- Model Evaluation & Residuals ---
Linear Regression R^2 Score (Training Set): 0.84710
Linear Regression R^2 Score (Test Set):     0.84069

--- Stochastic Gradient Descent (SGD) ---
R^2 Score (Unscaled SGD): -4789368278309869581949074055102464.00000
R^2 Score (Scaled SGD):   0.84061

Model Comparison:
Linear Regression R^2: 0.84069
Scaled SGD R^2:        0.84061
R^2 Score (Huber Loss):  0.66691
