
run_feature_selection <- function(df_data) {
  
  print(">>> [Module 02]  (LASSO + Stepwise)...")
  
  set.seed(12) 
  randnum <- createDataPartition(y = df_data$Result, p = 0.70, list = FALSE)    
  train_temp <- df_data[randnum, ]
  
  x_raw <- model.matrix(Result ~ ., data = train_temp)[, -1]
  y_raw <- train_temp$Result
  
  set.seed(123)
  cv_lasso <- cv.glmnet(x_raw, y_raw, family = "binomial", alpha = 1)
  png("./output/Figure_LASSO_Diagnostic.png", width = 1000, height = 500, res = 120)
  par(mfrow = c(1, 2))
  plot(cv_lasso)
  plot(cv_lasso$glmnet.fit, xvar = "lambda", label = TRUE)
  dev.off()
  coef_lasso <- coef(cv_lasso, s = "lambda.min")
  
  idx <- which(coef_lasso != 0)
  lasso_candidates <- rownames(coef_lasso)[idx]
  lasso_candidates <- lasso_candidates[lasso_candidates != "(Intercept)"]
  
  all_cols <- names(train_temp)
  clean_lasso_names <- c()
  for(name in lasso_candidates) {
    for(col in all_cols) {
      if(startsWith(name, col)) {
        clean_lasso_names <- c(clean_lasso_names, col)
        break
      }
    }
  }
  clean_lasso_names <- unique(clean_lasso_names)
  clean_lasso_names <- clean_lasso_names[clean_lasso_names != "Result"]
  
  print(paste("    -> LASSO:", length(clean_lasso_names)))
  
  formula_str <- paste("Result ~", paste(clean_lasso_names, collapse = " + "))
  full_model <- glm(as.formula(formula_str), data = train_temp, family = "binomial")
  
  final_model_aic <- stepAIC(full_model, direction = "backward", trace = 0)
  
  final_features_raw <- names(coef(final_model_aic))
  final_features_raw <- final_features_raw[final_features_raw != "(Intercept)"]
  
  final_11_features <- c()
  for(name in final_features_raw) {
    for(col in all_cols) {
      if(startsWith(name, col)) {
        final_11_features <- c(final_11_features, col)
        break
      }
    }
  }
  final_11_features <- unique(final_11_features)
  
  print("    -> Stepwise:")
  print(final_11_features)
  
  return(final_11_features)
}
