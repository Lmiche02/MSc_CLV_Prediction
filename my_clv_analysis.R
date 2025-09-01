# MASTER SCRIPT: Customer Lifetime Value Prediction
# Author: Luciano Micheli
# This script performs end-to-end CLV prediction analysis.

# 0. INSTALL REQUIRED PACKAGES (Run once) ####
# install.packages("tidyverse")
# install.packages("caret")
# install.packages("plotly")
# install.packages("CLVTools")
# install.packages("xgboost")
# install.packages("glmnet")
# install.packages("Ckmeans.1d.dp")

# 1. LOAD PACKAGES ####
library(tidyverse)
library(caret)
library(plotly)
library(CLVTools)
library(xgboost)
library(glmnet)

print("All packages loaded successfully!")

# 2. LOAD AND CLEAN DATA ####
cat("\n1. Loading and cleaning data...\n")

# Load the dataset
retail_data <- read_csv("data/Online Retail.csv")

# Clean the data: remove returns, negatives, and missing CustomerIDs
retail_clean <- retail_data %>%
  filter(
    Quantity > 0,
    UnitPrice > 0,
    !is.na(CustomerID)
  ) %>%
  distinct()

print(paste("Original rows:", nrow(retail_data)))
print(paste("Cleaned rows:", nrow(retail_clean)))

# 3. FEATURE ENGINEERING ####
cat("\n2. Creating customer features...\n")

# Calculate reference date (most recent invoice)
reference_date <- max(retail_clean$InvoiceDate)
print(paste("Reference date for Recency:", reference_date))

# Create customer-level features
customer_data <- retail_clean %>%
  group_by(CustomerID) %>%
  summarise(
    Recency = as.numeric(difftime(reference_date, max(InvoiceDate), units = "days")),
    Frequency = n_distinct(InvoiceNo),
    MonetaryValue = sum(Quantity * UnitPrice),
    AvgOrderValue = MonetaryValue / Frequency,
    InterpurchaseTime = ifelse(
      Frequency > 1,
      mean(as.numeric(difftime(sort(InvoiceDate)[-1], sort(InvoiceDate)[-length(InvoiceDate)], units = "days"))),
      NA
    )
  ) %>%
  ungroup()

print(paste("Number of customers:", nrow(customer_data)))

# 4. PREPARE DATA FOR MODELING ####
cat("\n3. Preparing data for machine learning...\n")

# Remove rows with missing values
ml_data <- customer_data %>%
  select(Recency, Frequency, MonetaryValue, AvgOrderValue, InterpurchaseTime) %>%
  drop_na()

# Split into features (X) and target (y)
X <- ml_data %>% select(-MonetaryValue)
y <- ml_data$MonetaryValue

# Split into train/test sets
set.seed(42)
train_index <- createDataPartition(y, p = 0.8, list = FALSE)
X_train <- X[train_index, ]
X_test <- X[-train_index, ]
y_train <- y[train_index]
y_test <- y[-train_index]

print(paste("Training set size:", nrow(X_train)))
print(paste("Test set size:", nrow(X_test)))

# 5. TRAIN MACHINE LEARNING MODELS ####
cat("\n4. Training machine learning models...\n")

# 5.1 Ridge Regression
cat("Training Ridge Regression...\n")
set.seed(42)
ridge_model <- cv.glmnet(
  x = as.matrix(X_train),
  y = y_train,
  alpha = 0,
  nfolds = 10
)
ridge_predictions <- predict(ridge_model, newx = as.matrix(X_test), s = "lambda.min")
ridge_rmse <- RMSE(ridge_predictions, y_test)

# 5.2 Lasso Regression
cat("Training Lasso Regression...\n")
set.seed(42)
lasso_model <- cv.glmnet(
  x = as.matrix(X_train),
  y = y_train,
  alpha = 1,
  nfolds = 10
)
lasso_predictions <- predict(lasso_model, newx = as.matrix(X_test), s = "lambda.min")
lasso_rmse <- RMSE(lasso_predictions, y_test)

# 5.3 XGBoost
cat("Training XGBoost... This may take a moment...\n")
dtrain <- xgb.DMatrix(data = as.matrix(X_train), label = y_train)
dtest <- xgb.DMatrix(data = as.matrix(X_test), label = y_test)

params <- list(
  objective = "reg:squarederror",
  eta = 0.1,
  max_depth = 6
)

set.seed(42)
xgb_model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 100,
  watchlist = list(train = dtrain, test = dtest),
  print_every_n = 10,
  early_stopping_rounds = 10
)

xgb_predictions <- predict(xgb_model, dtest)
xgb_rmse <- RMSE(xgb_predictions, y_test)

# Print results
results_df <- data.frame(
  Model = c("Ridge", "Lasso", "XGBoost"),
  RMSE = c(ridge_rmse, lasso_rmse, xgb_rmse)
)

print("Model Results:")
print(results_df)

# 6. CREATE VISUALIZATIONS ####
cat("\n5. Creating visualizations...\n")

# 6.1 Model Comparison Plot
model_comparison_plot <- ggplot(results_df, aes(x = Model, y = RMSE, fill = Model)) +
  geom_col() +
  geom_text(aes(label = round(RMSE, 0)), vjust = -0.5) +
  labs(title = "Model Performance Comparison",
       subtitle = "Lower RMSE is Better",
       y = "RMSE", x = "") +
  theme_minimal()

# 6.2 XGBoost Feature Importance
xgb_importance <- xgb.importance(model = xgb_model)
xgb_plot <- xgb.ggplot.importance(importance_matrix = xgb_importance, top_n = 5) +
  labs(title = "XGBoost Feature Importance",
       subtitle = "Which factors drive Customer Lifetime Value?") +
  theme_minimal()

# 6.3 Actual vs Predicted Plot
results_plot_df <- data.frame(
  Actual = y_test,
  Predicted = xgb_predictions
)

actual_vs_predicted_plot <- ggplot(results_plot_df, aes(x = Actual, y = Predicted)) +
  geom_point(alpha = 0.5) +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed") +
  labs(title = "XGBoost: Actual vs. Predicted CLV",
       x = "Actual Monetary Value",
       y = "Predicted Monetary Value") +
  theme_minimal()

# 7. SAVE EVERYTHING ####
cat("\n6. Saving plots and results...\n")

# Create plots directory
if (!dir.exists("../plots")) {
  dir.create("../plots")
}

# Save plots
png("../plots/01_Model_Comparison.png", width = 800, height = 600)
print(model_comparison_plot)
dev.off()

png("../plots/02_Feature_Importance.png", width = 800, height = 600)
print(xgb_plot)
dev.off()

png("../plots/03_Actual_vs_Predicted.png", width = 800, height = 600)
print(actual_vs_predicted_plot)
dev.off()

# Save results to CSV
write_csv(results_df, "../plots/model_results.csv")

# 8. FINAL SUMMARY ####
cat("\n7. Analysis complete! Summary:\n")
cat("- Best Model:", as.character(results_df$Model[which.min(results_df$RMSE)]), "\n")
cat("- Best RMSE:", min(results_df$RMSE), "\n")
cat("- Most Important Feature:", xgb_importance$Feature[1], "\n")
cat("\nCheck the '../plots' folder for all visualizations!\n")

# Display all plots in RStudio
print(model_comparison_plot)
print(xgb_plot)
print(actual_vs_predicted_plot)
