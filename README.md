# Customer Lifetime Value Prediction

This project predicts Customer Lifetime Value (CLV) using the Online Retail dataset. It compares traditional linear models (Ridge, Lasso) with a non-linear machine learning model (XGBoost).

## Results Summary

- **Best Model:** XGBoost
- **Best RMSE:** 1573.84
- **Most Important Feature:** AvgOrderValue and Frequency

## How to Run the Code

1.  **Clone this repository** to your local machine.
2.  **Open the project** in RStudio.
3.  **Place the `Online Retail.csv` file** in the `data/` folder.
4.  **Open and run** the `scripts/my_clv_analysis.R` script.

The script will:
- Install necessary packages (if not already installed)
- Load and clean the data
- Create customer features (Recency, Frequency, etc.)
- Train Ridge, Lasso, and XGBoost models
- Evaluate models and generate performance plots
- Save all results in the `plots/` folder

## Project Structure

```
MSc_CLV_Prediction/
├── data/                   # Original dataset
├── scripts/                # R script with full analysis
├── plots/                  # Generated visualizations
└── README.md              # This file
```

## Built With

- R
- tidyverse (dplyr, ggplot2)
- caret
- xgboost
- glmnet

## Author

Luciano Micheli - MSc Data Science, Birkbeck, University of London
