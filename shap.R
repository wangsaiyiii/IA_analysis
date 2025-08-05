
install.packages("xgboost")
install.packages("caret")
install.packages("pROC")
install.packages("ROCit")
install.packages("tibble")
install.packages("shapviz")


library(xgboost)
library(caret)
library(pROC)
library(ROCit)
library(tibble)
library(shapviz)


data <- read.csv("/Users/IA.csv")


set.seed(123)
inTrain <- createDataPartition(y = data$addiction, p = 0.8, list = FALSE)
traindata <- data[inTrain, ]
testdata <- data[-inTrain, ]


X_train <- traindata[, -which(colnames(traindata) == "addiction")]
y_train <- traindata$addiction
X_test <- testdata[, -which(colnames(testdata) == "addiction")]
y_test <- testdata$addiction


model_xgboost <- xgboost(data = as.matrix(X_train), 
                         label = as.numeric(as.character(y_train)),
                         objective = "binary:logistic", 
                         nrounds = 898,
                         max_depth = 15,
                         eta = 0.001,
                         colsample_bytree = 0.85,
                         subsample = 0.8,
                         min_child_weight = 6,
                         gamma = 1,
                         scale_pos_weight = 1,
                         verbose = 1)


traindata$pred <- predict(model_xgboost, as.matrix(X_train))
ROC_train <- round(auc(response = y_train, predictor = traindata$pred), 4)
CI_train <- ci(response = y_train, predictor = traindata$pred)
AUC_CI_train <- paste0("AUC=", round(CI_train[2], 3), ", 95%CI (", round(CI_train[1], 3), " - ", round(CI_train[3], 3), ")")


ROC_data <- rocit(score = traindata$pred, class = y_train)
m1 <- tibble(
  name = "Model",
  TPR = ROC_data$TPR,
  FPR = ROC_data$FPR,
  AUC = AUC_CI_train
)


pdf("ROC_train.pdf", 5, 5, family = "serif")
library(ggplot2)
ggplot(m1, aes(x = FPR, y = TPR)) +  
  geom_path() +  
  labs(x = "False Positive Rate (1-Specificity)",        
       y = "True Positive Rate (Sensitivity)") +  
  geom_abline(lty = 3) +  
  theme_classic() +  
  annotate("text", x = 0.6, y = 0.2, label = AUC_CI_train, colour = "black") +  
  scale_y_continuous(expand = c(0, 0)) +  
  scale_x_continuous(expand = c(0, 0)) +  
  theme(
    axis.ticks.length = unit(-0.1, "cm"),
    legend.position = c(0.7, 0.2),
    legend.title = element_blank(),
    strip.background = element_blank(),
    text = element_text(size = 15, color = "black")
  )
dev.off()


shap_xgboost <- shapviz(model_xgboost, X_pred = as.matrix(X_train), X = X_train)


sv_force(shap_xgboost, row_id = 2)



shap_xgboost <- shapviz(model_xgboost, X_pred = as.matrix(traindata[, colnames(X_train)]))


sv_waterfall(shap_xgboost, row_id = 14) 

shap_xgboost <- shapviz(model_xgboost, X_pred = as.matrix(traindata[, colnames(X_train)]))
sv_waterfall(shap_xgboost, row_id = 9) 


sv_importance(shap_xgboost,kind = "beeswarm")

sv_importance(shap_xgboost) + theme_bw()



sv_dependence(shap_xgboost, "Psychological.resilience", alpha = 0.5, size = 1.5, color_var = NULL) + theme_bw()
sv_dependence(shap_xgboost, "Self.esteem", alpha = 0.5, size = 1.5, color_var = NULL) + theme_bw()
sv_dependence(shap_xgboost, "School.connectedness", alpha = 0.5, size = 1.5, color_var = NULL) + theme_bw()
sv_dependence(shap_xgboost, "Negative.life.events", alpha = 0.5, size = 1.5, color_var = NULL) + theme_bw()
sv_dependence(shap_xgboost, "Parent.adolescent.cohesion", alpha = 0.5, size = 1.5, color_var = NULL) + theme_bw()


sv_dependence(
  shap_xgboost, 
  v = c("Psychological.resilience", "Self.esteem", "Grade", "Residence", "Maternal.educational.levels"), 
  alpha = 0.5, 
  size = 1.5
) + theme_bw()


shap_xgboost <- shapviz(model_xgboost, X_pred = as.matrix(X_train), X = X_train)


sv_dependence(
  shap_xgboost,
  v = "Self.esteem", 
  color_var = "Psychological.resilience",  
  alpha = 0.5,
  size = 1.5
) + theme_bw()




model_interaction <- lm(addiction ~ Psychological.resilience * Self.esteem + 
                          Grade + Residence + Maternal.educational.levels + 
                          family.economic.status + Academic.performance + 
                          Negative.life.events + School.connectedness + 
                          Parent.adolescent.cohesion, data = data)


summary(model_interaction)
