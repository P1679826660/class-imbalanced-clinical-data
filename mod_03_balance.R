#Split -> OneHot -> Clean Names -> smotefamily::SMOTE -> Format

run_balancing <- function(df_data, target_features) {
  
  print(">>> [Module 03]")
  
  set.seed(12) 
  randnum <- caret::createDataPartition(y = df_data$Result, p = 0.70, list = FALSE)    
  train_raw <- df_data[randnum, ]
  test_raw <- df_data[-randnum, ]
  
  train_subset <- train_raw[, c(target_features, "Result")]
  test_subset <- test_raw[, c(target_features, "Result")]
  
  dummies <- caret::dummyVars("Result ~ .", data = train_subset)
  train_encoded_x <- data.frame(predict(dummies, newdata = train_subset))
  
  train_y <- as.character(train_subset$Result)
  
  n_minority <- sum(train_y == "Yes")
  k_value <- min(5, n_minority - 1)
  
  if(k_value < 1) {
    warning("cant SMOTE")
    smote_data <- data.frame(train_encoded_x, Result = train_y)
  } else {
    set.seed(123)
    smote_obj <- smotefamily::SMOTE(
      X = train_encoded_x, 
      target = train_y, 
      K = k_value, 
      dup_size = 3 
    )
    
    smote_data <- smote_obj$data
    names(smote_data)[names(smote_data) == "class"] <- "Result"
  }
  
  
  smote_data[, -which(names(smote_data) == "Result")] <- 
    lapply(smote_data[, -which(names(smote_data) == "Result")], as.numeric)
  
  smote_data$Result <- factor(smote_data$Result, levels = c("No", "Yes"))
  
  colnames(smote_data) <- make.names(colnames(smote_data))
  
  test_encoded_x <- data.frame(predict(dummies, newdata = test_subset))
  colnames(test_encoded_x) <- make.names(colnames(test_encoded_x))
  
  feat_cols <- setdiff(colnames(smote_data), "Result")
  final_train <- smote_data[, c(feat_cols, "Result")]
  final_test_x <- test_encoded_x[, feat_cols]
  
  final_test_y_fac <- test_subset$Result 
  final_test_y_num <- ifelse(test_subset$Result == "Yes", 1, 0)
  
  print(paste("    -> final_train:", nrow(final_train)))
  
  return(list(
    train = final_train,
    test_x = final_test_x,
    test_y_fac = final_test_y_fac,
    test_y_num = final_test_y_num
  ))
}