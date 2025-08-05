
install.packages("neuralnet")  
install.packages("caTools")    
install.packages("pROC")      
install.packages("dplyr")      
install.packages("caret")      

library(neuralnet)
library(caTools)
library(pROC)
library(dplyr)
library(caret)
library(MLmetrics)


data <- read.csv("/Users/IA.csv")  


head(data)

data$addiction <- as.factor(data$addiction)


set.seed(123)  
split <- sample.split(data$addiction, SplitRatio = 0.8)  
trainData <- subset(data, split == TRUE)
testData <- subset(data, split == FALSE)


data_male <- data[data$Gender == 0, ]
data_female <- data[data$Gender == 1, ]


run_mlp_for_gender <- function(gender_data, gender) {
  auc_values <- c()
  auc_ci_lower <- c()
  auc_ci_upper <- c()
  accuracy_values <- c()
  precision_values <- c()
  recall_values <- c()
  f1_values <- c()
  brier_values <- c()
  

  folds <- createFolds(gender_data$addiction, k = 5, list = TRUE, returnTrain = TRUE)
  

  for(i in 1:5) {
    train_indices <- folds[[i]]
    trainData <- gender_data[train_indices, ]
    testData <- gender_data[-train_indices, ]
    
    
    mlp_model <- neuralnet(addiction ~ ., data = trainData, hidden = c(5), 
                           linear.output = FALSE, stepmax = 1e6, threshold = 0.01, rep = 1)
    
   
    predictions <- predict(mlp_model, testData, type = "response")
    predicted_classes <- factor(ifelse(predictions[, 2] > 0.5, 1, 0))
    
    
    test_conf_matrix <- confusionMatrix(predicted_classes, testData$addiction)
    
    
    train_predictions <- predict(mlp_model, trainData, type = "response")
    train_predicted_classes <- factor(ifelse(train_predictions[, 2] > 0.5, 1, 0))
    train_conf_matrix <- confusionMatrix(train_predicted_classes, trainData$addiction)
    
   
    test_roc_curve <- roc(testData$addiction, predictions[, 2])
    test_auc_value <- auc(test_roc_curve)
    test_auc_ci <- ci.auc(test_roc_curve)  
    
    
    train_roc_curve <- roc(trainData$addiction, train_predictions[, 2])
    train_auc_value <- auc(train_roc_curve)
    train_auc_ci <- ci.auc(train_roc_curve)  
    
  
    test_brier_score <- mean((as.numeric(predicted_classes) - as.numeric(testData$addiction))^2)
    
    
    train_brier_score <- mean((as.numeric(train_predicted_classes) - as.numeric(trainData$addiction))^2)
    
    
    test_precision <- posPredValue(predicted_classes, testData$addiction)
    test_recall <- sensitivity(predicted_classes, testData$addiction)
    test_f1_score <- F1_Score(predicted_classes, testData$addiction)
    
    
    train_precision <- posPredValue(train_predicted_classes, trainData$addiction)
    train_recall <- sensitivity(train_predicted_classes, trainData$addiction)
    train_f1_score <- F1_Score(train_predicted_classes, trainData$addiction)
    
    
    auc_values <- c(auc_values, test_auc_value)
    auc_ci_lower <- c(auc_ci_lower, test_auc_ci[1])
    auc_ci_upper <- c(auc_ci_upper, test_auc_ci[3])
    accuracy_values <- c(accuracy_values, test_conf_matrix$overall['Accuracy'])
    precision_values <- c(precision_values, test_precision)
    recall_values <- c(recall_values, test_recall)
    f1_values <- c(f1_values, test_f1_score)
    brier_values <- c(brier_values, test_brier_score)
    
    
    cat("\nFold", i, " (", gender, ")\n")
    cat("--------\n")
    
    
    cat("Train AUC:", train_auc_value, " (95% CI: ", train_auc_ci[1], "-", train_auc_ci[3], ")\n")
    cat("Train Accuracy:", train_conf_matrix$overall['Accuracy'], "\n")
    cat("Train Precision:", train_precision, "\n")
    cat("Train Recall:", train_recall, "\n")
    cat("Train F1:", train_f1_score, "\n")
    cat("Train Brier Score:", train_brier_score, "\n")
    
  
    cat("Test AUC:", test_auc_value, " (95% CI: ", test_auc_ci[1], "-", test_auc_ci[3], ")\n")
    cat("Test Accuracy:", test_conf_matrix$overall['Accuracy'], "\n")
    cat("Test Precision:", test_precision, "\n")
    cat("Test Recall:", test_recall, "\n")
    cat("Test F1:", test_f1_score, "\n")
    cat("Test Brier Score:", test_brier_score, "\n")
  }
  

  cat("\n5-Fold Cross Validation Average Results (", gender, "):\n")
  cat("--------------------------------------------------\n")
  cat("Average Test AUC:", mean(auc_values), "\n")
  cat("Average Test AUC 95% CI: [", mean(auc_ci_lower), "-", mean(auc_ci_upper), "]\n")
  cat("Average Test Accuracy:", mean(accuracy_values), "\n")
  cat("Average Test Precision:", mean(precision_values), "\n")
  cat("Average Test Recall:", mean(recall_values), "\n")
  cat("Average Test F1:", mean(f1_values), "\n")
  cat("Average Test Brier Score:", mean(brier_values), "\n")
}


run_mlp_for_gender(data_male, "Male")

run_mlp_for_gender(data_female, "Female")
