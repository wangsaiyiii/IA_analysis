library(caret)
library(pROC)
library(randomForest)
library(xgboost)
library(lightgbm)
library(MLmetrics)


data <- read.csv("/Users/IA.csv")
colnames(data) <- make.names(colnames(data))
data$addiction <- as.factor(data$addiction)


data_male <- data[data$Gender == 0, ]
data_female <- data[data$Gender == 1, ]


preProc_male <- preProcess(data_male[, -which(names(data_male) == "addiction")], method = c("center", "scale"))
data_male[, -which(names(data_male) == "addiction")] <- predict(preProc_male, data_male[, -which(names(data_male) == "addiction")])

preProc_female <- preProcess(data_female[, -which(names(data_female) == "addiction")], method = c("center", "scale"))
data_female[, -which(names(data_female) == "addiction")] <- predict(preProc_female, data_female[, -which(names(data_female) == "addiction")])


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

logit_results_male <- data.frame()
logit_results_female <- data.frame()

for (gender_data in list(data_male, data_female)) {
  if (identical(gender_data, data_male)) {
    gender <- "Male"
    logit_results <- logit_results_male
  } else {
    gender <- "Female"
    logit_results <- logit_results_female
  }
  
  train_data <- gender_data
  test_data <- gender_data  
  
  train_folds <- createFolds(train_data$addiction, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in 1:5) {
    val_idx <- train_folds[[i]]
    cv_train <- train_data[-val_idx, ]
    cv_val <- train_data[val_idx, ]
    
    
    model <- glm(addiction ~ ., data = cv_train, family = "binomial")
    
    
    prob_val <- predict(model, newdata = cv_val, type = "response")
    pred_val <- ifelse(prob_val > 0.5, 1, 0)
    logit_results <- rbind(logit_results,
                           evaluate_model(prob_val, pred_val, cv_val$addiction, paste("Logistic (Train CV -", gender, ")"), i))
    
    
    prob_val_test <- predict(model, newdata = test_data, type = "response")
    pred_val_test <- ifelse(prob_val_test > 0.5, 1, 0)
    logit_results <- rbind(logit_results,
                           evaluate_model(prob_val_test, pred_val_test, test_data$addiction, paste("Logistic (Test CV -", gender, ")"), i))
  }
  
  
  if (gender == "Male") {
    logit_results_male <- logit_results
  } else {
    logit_results_female <- logit_results
  }
}


logit_avg_results_male <- logit_results_male %>%
  group_by(Model) %>%
  summarise(across(c(AUC, AUC_Lower_CI, AUC_Upper_CI, Accuracy, Precision, Recall, F1, Brier_Score), mean))

logit_avg_results_female <- logit_results_female %>%
  group_by(Model) %>%
  summarise(across(c(AUC, AUC_Lower_CI, AUC_Upper_CI, Accuracy, Precision, Recall, F1, Brier_Score), mean))


logit_avg_results_male
logit_avg_results_female

rf_results_male <- data.frame()
rf_results_female <- data.frame()


for (gender_data in list(data_male, data_female)) {
  if (identical(gender_data, data_male)) {
    gender <- "Male"
    rf_results <- rf_results_male
  } else {
    gender <- "Female"
    rf_results <- rf_results_female
  }
  
  train_data <- gender_data
  test_data <- gender_data  
  

  train_folds <- createFolds(train_data$addiction, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in 1:5) {
    val_idx <- train_folds[[i]]
    cv_train <- train_data[-val_idx, ]
    cv_val <- train_data[val_idx, ]
    

    rf_model <- randomForest(addiction ~ ., data = cv_train, ntree = 200, mtry = 5)
    
    prob_val <- predict(rf_model, newdata = cv_val, type = "prob")[, 2]
    pred_val <- ifelse(prob_val > 0.5, 1, 0)
    rf_results <- rbind(rf_results, evaluate_model(prob_val, pred_val, cv_val$addiction, paste("Random Forest (Train CV -", gender, ")", sep = ""), i))
    
   
    prob_val_test <- predict(rf_model, newdata = test_data, type = "prob")[, 2]
    pred_val_test <- ifelse(prob_val_test > 0.5, 1, 0)
    rf_results <- rbind(rf_results, evaluate_model(prob_val_test, pred_val_test, test_data$addiction, paste("Random Forest (Test CV -", gender, ")", sep = ""), i))
  }
  
 
  if (identical(gender_data, data_male)) {
    rf_results_male <- rf_results
  } else {
    rf_results_female <- rf_results
  }
}


rf_avg_results_male <- rf_results_male %>%
  group_by(Model) %>%
  summarise(across(c(AUC, AUC_Lower_CI, AUC_Upper_CI, Accuracy, Precision, Recall, F1, Brier_Score), mean))

rf_avg_results_female <- rf_results_female %>%
  group_by(Model) %>%
  summarise(across(c(AUC, AUC_Lower_CI, AUC_Upper_CI, Accuracy, Precision, Recall, F1, Brier_Score), mean))


rf_avg_results_male
rf_avg_results_female



cv_train$addiction <- as.numeric(as.character(cv_train$addiction))
cv_val$addiction <- as.numeric(as.character(cv_val$addiction))


dtrain <- xgb.DMatrix(data = as.matrix(cv_train[, -which(names(cv_train) == "addiction")]), label = cv_train$addiction)
dval <- xgb.DMatrix(data = as.matrix(cv_val[, -which(names(cv_val) == "addiction")]), label = cv_val$addiction)


params <- list(
  objective = "binary:logistic",
  eval_metric = "logloss",
  max_depth = 6,
  eta = 0.1,
  nthread = 4
)
xgb_model <- xgb.train(params = params, data = dtrain, nrounds = 100)


prob_val <- predict(xgb_model, newdata = dval)
pred_val <- ifelse(prob_val > 0.5, 1, 0)


xgb_results_male <- data.frame()
xgb_results_female <- data.frame()


for (gender_data in list(data_male, data_female)) {
  if (identical(gender_data, data_male)) {
    gender <- "Male"
    xgb_results <- xgb_results_male
  } else {
    gender <- "Female"
    xgb_results <- xgb_results_female
  }
  

  train_folds_gender <- createFolds(gender_data$addiction, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in 1:5) {
    val_idx <- train_folds_gender[[i]]
    cv_train <- gender_data[-val_idx, ]
    cv_val <- gender_data[val_idx, ]
    

    dtrain <- xgb.DMatrix(data = as.matrix(cv_train[, -which(names(cv_train) == "addiction")]),
                          label = as.numeric(as.character(cv_train$addiction)))
    dtest <- xgb.DMatrix(data = as.matrix(cv_val[, -which(names(cv_val) == "addiction")]))
    
    xgb_model <- xgboost(data = dtrain, objective = "binary:logistic", nrounds = 898,
                         max_depth = 15, eta = 0.001, colsample_bytree = 0.85, subsample = 0.8,
                         min_child_weight = 6, gamma = 1, scale_pos_weight = 1, verbose = 0)
    

    prob_val <- predict(xgb_model, newdata = dtest)
    pred_val <- ifelse(prob_val > 0.5, 1, 0)
    xgb_results <- rbind(xgb_results,
                         evaluate_model(prob_val, pred_val, cv_val$addiction, 
                                        paste("XGBoost (Train CV -", gender, ")"), i, gender))
    

    prob_val_test <- predict(xgb_model, newdata = as.matrix(gender_data[, -which(names(gender_data) == "addiction")]))
    pred_val_test <- ifelse(prob_val_test > 0.5, 1, 0)
    xgb_results <- rbind(xgb_results,
                         evaluate_model(prob_val_test, pred_val_test, gender_data$addiction, 
                                        paste("XGBoost (Test CV -", gender, ")"), i, gender))
  }
  

  if (gender == "Male") {
    xgb_results_male <- xgb_results
  } else {
    xgb_results_female <- xgb_results
  }
}


xgb_avg_results_male <- xgb_results_male %>%
  group_by(Model) %>%
  summarise(across(c(AUC, AUC_Lower_CI, AUC_Upper_CI, Accuracy, Precision, Recall, F1, Brier_Score), mean))

xgb_avg_results_female <- xgb_results_female %>%
  group_by(Model) %>%
  summarise(across(c(AUC, AUC_Lower_CI, AUC_Upper_CI, Accuracy, Precision, Recall, F1, Brier_Score), mean))


xgb_avg_results_male
xgb_avg_results_female

library(lightgbm)

lgb_results_male <- data.frame()
lgb_results_female <- data.frame()


for (gender_data in list(data_male, data_female)) {
  if (identical(gender_data, data_male)) {
    gender <- "Male"
    lgb_results <- lgb_results_male
  } else {
    gender <- "Female"
    lgb_results <- lgb_results_female
  }
  

  train_folds_gender <- createFolds(gender_data$addiction, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in 1:5) {
    val_idx <- train_folds_gender[[i]]
    cv_train <- gender_data[-val_idx, ]
    cv_val <- gender_data[val_idx, ]
    
   
    dtrain <- lgb.Dataset(data = as.matrix(cv_train[, -which(names(cv_train) == "addiction")]),
                          label = as.numeric(as.character(cv_train$addiction)))
    dval <- lgb.Dataset(data = as.matrix(cv_val[, -which(names(cv_val) == "addiction")]),
                        label = as.numeric(as.character(cv_val$addiction)))
    
    param <- list(objective = "binary", metric = "binary_error", 
                  max_depth = 15, learning_rate = 0.001, num_leaves = 31,
                  feature_fraction = 0.85, bagging_fraction = 0.8,
                  min_data_in_leaf = 6, lambda_l1 = 1, lambda_l2 = 1)
    
    lgb_model <- lgb.train(params = param, data = dtrain, nrounds = 898, 
                           valids = list(val = dval), early_stopping_rounds = 50, verbose = 0)
    
   
    prob_val <- predict(lgb_model, newdata = as.matrix(cv_val[, -which(names(cv_val) == "addiction")]))
    pred_val <- ifelse(prob_val > 0.5, 1, 0)
    lgb_results <- rbind(lgb_results,
                         evaluate_model(prob_val, pred_val, cv_val$addiction, 
                                        paste("LightGBM (Train CV -", gender, ")"), i, gender))
    
    
    prob_val_test <- predict(lgb_model, newdata = as.matrix(gender_data[, -which(names(gender_data) == "addiction")]))
    pred_val_test <- ifelse(prob_val_test > 0.5, 1, 0)
    lgb_results <- rbind(lgb_results,
                         evaluate_model(prob_val_test, pred_val_test, gender_data$addiction, 
                                        paste("LightGBM (Test CV -", gender, ")"), i, gender))
  }
  
 
  if (gender == "Male") {
    lgb_results_male <- lgb_results
  } else {
    lgb_results_female <- lgb_results
  }
}


lgb_avg_results_male <- lgb_results_male %>%
  group_by(Model) %>%
  summarise(across(c(AUC, AUC_Lower_CI, AUC_Upper_CI, Accuracy, Precision, Recall, F1, Brier_Score), mean))

lgb_avg_results_female <- lgb_results_female %>%
  group_by(Model) %>%
  summarise(across(c(AUC, AUC_Lower_CI, AUC_Upper_CI, Accuracy, Precision, Recall, F1, Brier_Score), mean))


lgb_avg_results_male
lgb_avg_results_female
