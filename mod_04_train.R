
run_training <- function(data_pack) {
  
  print(">>> [Module 04] ")
  
  train_df <- data_pack$train
  
  x_mat <- as.matrix(train_df[, -ncol(train_df)])
  y_vec <- ifelse(train_df$Result == "Yes", 1, 0)
  
  models <- list()
  
  # 1. Logistic Regression
  print("    -> Training LR...")
  models$lr <- glm(Result ~ ., data = train_df, family = "binomial")
  
  # 2. Random Forest
  print("    -> Training RF...")
  set.seed(123)
  models$rf <- randomForest(x = x_mat, y = train_df$Result, ntree = 500)
  
  # 3. XGBoost
  print("    -> Training XGB...")
  dtrain <- xgb.DMatrix(data = x_mat, label = y_vec)
  set.seed(123)
  params_xgb <- list(objective = "binary:logistic", eval_metric = "auc", max_depth = 4, eta = 0.1)
  models$xgb <- xgb.train(params = params_xgb, data = dtrain, nrounds = 100, verbose = 0)
  
  # 4. LightGBM
  print("    -> Training LGB...")
  dtrain_lgb <- lgb.Dataset(data = x_mat, label = y_vec)
  params_lgb <- list(objective = "binary", metric = "auc", learning_rate = 0.1, num_leaves = 31, verbose = -1)
  models$lgb <- lgb.train(params = params_lgb, data = dtrain_lgb, nrounds = 100, verbose = -1)
  
  # 5. KNN
  print("    -> Training KNN...")
  set.seed(123)
  models$knn <- train(Result ~ ., data = train_df, method = "kknn",
                      trControl = trainControl(method = "none"), 
                      tuneGrid = expand.grid(kmax = 9, distance = 2, kernel = "optimal"))
  
  # 6. SVM
  print("    -> Training SVM...")
  set.seed(123)
  models$svm <- svm(x = x_mat, y = train_df$Result, kernel = "radial", probability = TRUE)
  
  # 7. Neural Network
  print("    -> Training NNET...")
  train_nnet <- train_df
  train_nnet$Result <- as.numeric(train_nnet$Result) - 1 
  f <- as.formula(paste("Result ~", paste(colnames(x_mat), collapse = " + ")))
  set.seed(123)
  models$nnet <- neuralnet(f, data = train_nnet, hidden = 3, linear.output = FALSE, stepmax = 1e6)
  
  return(models)
}