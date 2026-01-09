run_dca_plot <- function(trained_models, data_pack) {
  print("DCA")
  
  test_df <- data_pack$test_x
  test_mat <- as.matrix(test_df)
  
  test_data <- test_df
  test_data$Status <- data_pack$test_y_num
  
  
  # 1. Logistic Regression
  test_data$LR <- predict(trained_models$lr, newdata = test_df, type = "response")
  
  # 2. Random Forest
  test_data$RF <- predict(trained_models$rf, newdata = test_mat, type = "prob")[, "Yes"]
  
  # 3. XGBoost
  test_data$XGB <- predict(trained_models$xgb, newdata = xgboost::xgb.DMatrix(data = test_mat))
  
  # 4. LightGBM
  test_data$LGB <- predict(trained_models$lgb, test_mat)
  
  # 5. Neural Network
  test_data$NNET <- neuralnet::compute(trained_models$nnet, test_df)$net.result[, 1]
  
  dca_lr   <- decision_curve(Status ~ LR, data = test_data, confidence.intervals = FALSE)
  dca_rf   <- decision_curve(Status ~ RF, data = test_data, confidence.intervals = FALSE)
  dca_xgb  <- decision_curve(Status ~ XGB, data = test_data, confidence.intervals = FALSE)
  dca_lgb  <- decision_curve(Status ~ LGB, data = test_data, confidence.intervals = FALSE)
  dca_nnet <- decision_curve(Status ~ NNET, data = test_data, confidence.intervals = FALSE)
  
  png("./output/Figure_DCA_Comparison.png", width = 800, height = 800, res = 120)
  
  plot_decision_curve(
    list(dca_lr, dca_rf, dca_xgb, dca_lgb, dca_nnet), 
    curve.names = c("Logistic Regression", "Random Forest", "XGBoost", "LightGBM", "Neural Network"),
    col = c("#E41A1C", "#4DAF4A", "#377EB8", "#984EA3", "#FF7F00"),
    xlab = "Threshold Probability",
    ylab = "Net Benefit",
    main = "Clinical Decision Curve Analysis"
  )
  
  dev.off()
}

run_calibration_plot <- function(data_pack, prob_vec, model_name) {
  print(paste("model_name", model_name))
  
  y_true <- data_pack$test_y_num
  
  png(paste0("./output/Figure_Calibration_", model_name, ".png"), width = 800, height = 800, res = 120)
  rms::val.prob(prob_vec, y_true, m = 20, cex = 0.8)
  dev.off()
}

run_metrics_heatmap <- function(final_results) {
  print("heatmap")
  
  plot_df <- final_results
  row_labels <- plot_df$Model
  mat_data <- plot_df[, -1]
  mat_data <- apply(mat_data, 2, as.numeric)
  rownames(mat_data) <- row_labels
  
  png("./output/Figure_Metrics_Heatmap.png", width = 900, height = 600, res = 120)
  pheatmap(mat_data, 
           display_numbers = TRUE, 
           cluster_cols = FALSE, 
           cluster_rows = TRUE,
           color = colorRampPalette(c("#F7FBFF", "#08306B"))(100),
           main = "Model Performance Metrics Comparison")
  dev.off()
}