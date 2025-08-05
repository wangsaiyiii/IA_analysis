library(caret)
library(pROC)
library(randomForest)
library(xgboost)
library(lightgbm)
library(MLmetrics)


data <- read.csv("/Users/IA.csv")
colnames(data) <- make.names(colnames(data))
data$addiction <- as.factor(data$addiction)


X <- data[, -which(names(data) == "addiction")]
y <- data$addiction
preProc <- preProcess(X, method = c("center", "scale"))
X <- predict(preProc, X)
data <- cbind(X, addiction = y)


set.seed(123)
train_index <- createDataPartition(data$addiction, p = 0.8, list = FALSE)
train_data <- data[train_index, ]
test_data <- data[-train_index, ]

evaluate_model <- function(prob, pred, y_true, model_name, fold) {
  roc_curve <- roc(as.numeric(as.character(y_true)), prob)
  auc_val <- auc(roc_curve)
  auc_ci <- ci.auc(roc_curve)
  brier <- mean((as.numeric(as.character(y_true)) - prob)^2)
  acc <- Accuracy(as.numeric(as.character(y_true)), pred)
  f1 <- F1_Score(as.numeric(as.character(y_true)), pred)
  prec <- Precision(as.numeric(as.character(y_true)), pred)
  rec <- Recall(as.numeric(as.character(y_true)), pred)
  
  return(data.frame(
    Fold = fold,
    Model = model_name,
    AUC = auc_val,
    AUC_Lower_CI = auc_ci[1],
    AUC_Upper_CI = auc_ci[3],
    Accuracy = acc,
    Precision = prec,
    Recall = rec,
    F1 = f1,
    Brier_Score = brier
  ))
}

logit_results <- data.frame()
train_folds <- createFolds(train_data$addiction, k = 5, list = TRUE, returnTrain = FALSE)

for (i in 1:5) {
  val_idx <- train_folds[[i]]
  cv_train <- train_data[-val_idx, ]
  cv_val <- train_data[val_idx, ]
  

  model <- glm(addiction ~ ., data = cv_train, family = "binomial")
  

  prob_val <- predict(model, newdata = cv_val, type = "response")
  pred_val <- ifelse(prob_val > 0.5, 1, 0)
  logit_results <- rbind(logit_results,
                         evaluate_model(prob_val, pred_val, cv_val$addiction, "Logistic (Train CV)", i))
  

  prob_val_test <- predict(model, newdata = test_data, type = "response")
  pred_val_test <- ifelse(prob_val_test > 0.5, 1, 0)
  logit_results <- rbind(logit_results,
                         evaluate_model(prob_val_test, pred_val_test, test_data$addiction, "Logistic (Test CV)", i))
}


logit_avg_results <- logit_results %>%
  group_by(Model) %>%
  summarise(across(c(AUC, AUC_Lower_CI, AUC_Upper_CI, Accuracy, Precision, Recall, F1, Brier_Score), mean))

rf_results <- data.frame()
for (i in 1:5) {
  val_idx <- train_folds[[i]]
  cv_train <- train_data[-val_idx, ]
  cv_val <- train_data[val_idx, ]
  

  rf_model <- randomForest(addiction ~ ., data = cv_train, ntree = 200, mtry = 5)
  

  prob_val <- predict(rf_model, newdata = cv_val, type = "prob")[, 2]
  pred_val <- ifelse(prob_val > 0.5, 1, 0)
  rf_results <- rbind(rf_results, evaluate_model(prob_val, pred_val, cv_val$addiction, "Random Forest (Train CV)", i))
  

  prob_val_test <- predict(rf_model, newdata = test_data, type = "prob")[, 2]
  pred_val_test <- ifelse(prob_val_test > 0.5, 1, 0)
  rf_results <- rbind(rf_results, evaluate_model(prob_val_test, pred_val_test, test_data$addiction, "Random Forest (Test CV)", i))
}


rf_avg_results <- rf_results %>%
  group_by(Model) %>%
  summarise(across(c(AUC, AUC_Lower_CI, AUC_Upper_CI, Accuracy, Precision, Recall, F1, Brier_Score), mean))


xgb_results <- data.frame()
for (i in 1:5) {
  val_idx <- train_folds[[i]]
  cv_train <- train_data[-val_idx, ]
  cv_val <- train_data[val_idx, ]
  

  dtrain <- xgb.DMatrix(data = as.matrix(cv_train[, -ncol(cv_train)]),
                        label = as.numeric(as.character(cv_train$addiction)))
  dtest <- xgb.DMatrix(data = as.matrix(cv_val[, -ncol(cv_val)]))
  
  xgb_model <- xgboost(data = dtrain, objective = "binary:logistic", nrounds = 898,
                       max_depth = 15, eta = 0.001, colsample_bytree = 0.85, subsample = 0.8,
                       min_child_weight = 6, gamma = 1, scale_pos_weight = 1, verbose = 0)
  

  prob_val <- predict(xgb_model, newdata = dtest)
  pred_val <- ifelse(prob_val > 0.5, 1, 0)
  xgb_results <- rbind(xgb_results, evaluate_model(prob_val, pred_val, cv_val$addiction, "XGBoost (Train CV)", i))
  

  prob_val_test <- predict(xgb_model, newdata = as.matrix(test_data[, -ncol(test_data)]))
  pred_val_test <- ifelse(prob_val_test > 0.5, 1, 0)
  xgb_results <- rbind(xgb_results, evaluate_model(prob_val_test, pred_val_test, test_data$addiction, "XGBoost (Test CV)", i))
}

xgb_avg_results <- xgb_results %>%
  group_by(Model) %>%
  summarise(across(c(AUC, AUC_Lower_CI, AUC_Upper_CI, Accuracy, Precision, Recall, F1, Brier_Score), mean))

lgb_results <- data.frame()
for (i in 1:5) {
  val_idx <- train_folds[[i]]
  cv_train <- train_data[-val_idx, ]
  cv_val <- train_data[val_idx, ]
  
  lgb_train <- lgb.Dataset(as.matrix(cv_train[, -ncol(cv_train)]),
                           label = as.numeric(as.character(cv_train$addiction)))
  
  lgb_model <- lightgbm(data = lgb_train, params = list(objective = "binary", num_leaves = 50,
                                                        learning_rate = 0.01, feature_fraction = 0.9,
                                                        bagging_fraction = 0.85, max_depth = -1),
                        nrounds = 500, verbose = -1)
  
  prob_val <- predict(lgb_model, as.matrix(cv_val[, -ncol(cv_val)]))
  pred_val <- ifelse(prob_val > 0.5, 1, 0)
  lgb_results <- rbind(lgb_results, evaluate_model(prob_val, pred_val, cv_val$addiction, "LightGBM (Train CV)", i))
  
  
  prob_val_test <- predict(lgb_model, as.matrix(test_data[, -ncol(test_data)]))
  pred_val_test <- ifelse(prob_val_test > 0.5, 1, 0)
  lgb_results <- rbind(lgb_results, evaluate_model(prob_val_test, pred_val_test, test_data$addiction, "LightGBM (Test CV)", i))
}


lgb_avg_results <- lgb_results %>%
  group_by(Model) %>%
  summarise(across(c(AUC, AUC_Lower_CI, AUC_Upper_CI, Accuracy, Precision, Recall, F1, Brier_Score), mean))


logit_avg_results
rf_avg_results
xgb_avg_results
lgb_avg_results
