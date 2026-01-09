

run_evaluation <- function(models, data_pack) {
  
  print(">>> [Module 05] ")
  
  test_df <- data_pack$test_x
  test_mat <- as.matrix(test_df)
  actual_fac <- data_pack$test_y_fac
  actual_num <- data_pack$test_y_num
  
  results_list <- list()
  
  calc <- function(name, prob) {
    prob <- as.numeric(prob)
    prob <- pmax(pmin(prob, 1 - 1e-15), 1e-15) 
    
    roc_obj <- roc(actual_num, prob, quiet = TRUE)
    pred_class <- factor(ifelse(prob > 0.5, "Yes", "No"), levels = c("No", "Yes"))
    cm <- confusionMatrix(pred_class, actual_fac, positive = "Yes")
    brier <- mean((prob - actual_num)^2)
    
    return(c(Model = name, 
             AUC = round(as.numeric(auc(roc_obj)), 4), 
             Brier = round(brier, 4),
             Acc = round(cm$overall["Accuracy"], 4), 
             Sens = round(cm$byClass["Sensitivity"], 4),
             Spec = round(cm$byClass["Specificity"], 4),
             F1 = round(cm$byClass["F1"], 4)))
  }
  
  # 1. LR
  p_lr <- predict(models$lr, newdata = test_df, type = "response")
  results_list[[1]] <- calc("Logistic Regression", p_lr)
  
  # 2. RF
  p_rf <- predict(models$rf, newdata = test_mat, type = "prob")[, "Yes"]
  results_list[[2]] <- calc("Random Forest", p_rf)
  
  # 3. XGB
  p_xgb <- predict(models$xgb, newdata = xgb.DMatrix(data = test_mat))
  results_list[[3]] <- calc("XGBoost", p_xgb)
  
  # 4. LGB 
  p_lgb <- predict(models$lgb, test_mat)
  results_list[[4]] <- calc("LightGBM", p_lgb)
  
  # 5. KNN
  p_knn <- predict(models$knn, newdata = test_df, type = "prob")[, "Yes"]
  results_list[[5]] <- calc("KNN", p_knn)
  
  # 6. SVM
  p_svm <- attr(predict(models$svm, newdata = test_mat, probability = TRUE), "probabilities")[, "Yes"]
  results_list[[6]] <- calc("SVM", p_svm)
  
  # 7. NNET
  p_nnet <- compute(models$nnet, test_df)$net.result[, 1]
  results_list[[7]] <- calc("Neural Network", p_nnet)
  
  final_df <- as.data.frame(do.call(rbind, results_list))
  return(final_df)
}