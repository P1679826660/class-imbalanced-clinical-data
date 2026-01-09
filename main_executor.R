rm(list = ls())
options(warn = -1)

if (!require("pacman")) install.packages("pacman")
library(pacman)
if(!dir.exists("./output")) dir.create("./output")

p_load(
  caret, dplyr, Matrix,
  glmnet, MASS,
  smotefamily,
  randomForest, xgboost, lightgbm, kknn, e1071, neuralnet,
  pROC, ggplot2,
  kernelshap, shapviz,
  rmda, rms, pheatmap 
)


INPUT_FILE <- "Data Sheet 2.csv"
MODULE_DIR <- "./modules"

source(file.path(MODULE_DIR, "mod_01_preprocess.R"))
source(file.path(MODULE_DIR, "mod_02_select_feat.R"))
source(file.path(MODULE_DIR, "mod_03_balance.R"))
source(file.path(MODULE_DIR, "mod_04_train.R"))
source(file.path(MODULE_DIR, "mod_05_evaluate.R"))
source(file.path(MODULE_DIR, "mod_06_explain.R")) 
source(file.path(MODULE_DIR, "mod_08_viz_ext.R")) 

raw_data <- run_preprocess(INPUT_FILE)

target_features <- run_feature_selection(raw_data)

data_pack <- run_balancing(raw_data, target_features)

trained_models <- run_training(data_pack)

final_results <- run_evaluation(trained_models, data_pack)
print(final_results)

shap_res <- run_explanation(trained_models$lr, data_pack)

print(shap_res$importance)

if(!dir.exists("./output")) dir.create("./output")

write.csv(final_results, "./output/Model_Performance_Metrics.csv", row.names = FALSE)
write.csv(shap_res$importance, "./output/SHAP_Importance_LR.csv", row.names = FALSE)

pdf("./output/Figure_SHAP_Beeswarm_LR.pdf", width = 10, height = 7)
print(sv_importance(shap_res$shap_obj, kind = "beeswarm", show_numbers = TRUE))
dev.off()

png("./output/Figure_SHAP_Beeswarm_LR.png", width = 1000, height = 700, res = 120)
print(sv_importance(shap_res$shap_obj, kind = "beeswarm", show_numbers = TRUE))
dev.off()

prob_lr   <- predict(trained_models$lr, newdata = data_pack$test_x, type = "response")
prob_rf   <- predict(trained_models$rf, newdata = data_pack$test_x, type = "prob")[, "Yes"]
prob_xgb  <- predict(trained_models$xgb, as.matrix(data_pack$test_x))
prob_lgb  <- predict(trained_models$lgb, as.matrix(data_pack$test_x))
prob_knn  <- predict(trained_models$knn, newdata = data_pack$test_x, type = "prob")[, "Yes"]
prob_svm  <- attr(predict(trained_models$svm, newdata = data_pack$test_x, probability = TRUE), "probabilities")[, "Yes"]
prob_nnet <- neuralnet::compute(trained_models$nnet, data_pack$test_x)$net.result[, 1]

roc_list <- list(
  "LR"   = roc(data_pack$test_y_num, prob_lr, quiet = TRUE),
  "RF"   = roc(data_pack$test_y_num, prob_rf, quiet = TRUE),
  "XGB"  = roc(data_pack$test_y_num, prob_xgb, quiet = TRUE),
  "LGB"  = roc(data_pack$test_y_num, prob_lgb, quiet = TRUE),
  "KNN"  = roc(data_pack$test_y_num, prob_knn, quiet = TRUE),
  "SVM"  = roc(data_pack$test_y_num, prob_svm, quiet = TRUE),
  "NNET" = roc(data_pack$test_y_num, prob_nnet, quiet = TRUE)
)

pdf("./output/Figure_ROC_Comparison.pdf", width = 7, height = 7)

plot(roc_list$LR, col = "#E41A1C", lwd = 3, 
     main = "ROC Curves Comparison",
     xlab = "1 - Specificity", ylab = "Sensitivity",
     legacy.axes = TRUE, grid = TRUE, asp = 1) 

lines(roc_list$NNET, col = "#A65628", lwd = 2)
lines(roc_list$RF,   col = "#4DAF4A", lwd = 2)
lines(roc_list$XGB,  col = "#377EB8", lwd = 2)
lines(roc_list$LGB,  col = "#984EA3", lwd = 2)
lines(roc_list$KNN,  col = "#FF7F00", lwd = 2)
lines(roc_list$SVM,  col = "#F781BF", lwd = 2)

legend_labels <- sapply(names(roc_list), function(name) {
  sprintf("%s (AUC = %.3f)", name, as.numeric(roc_list[[name]]$auc))
})

legend("bottomright", legend = legend_labels,
       col = c("#E41A1C", "#4DAF4A", "#377EB8", "#984EA3", "#FF7F00", "#F781BF", "#A65628"),
       lwd = 2, cex = 0.8, bty = "n")
dev.off()


if(exists("run_dca_plot")) {
  run_dca_plot(trained_models, data_pack)
}

if(exists("run_calibration_plot")) {
  run_calibration_plot(data_pack, prob_lr, "Logistic_Regression")
}

if(exists("run_metrics_heatmap")) {
  run_metrics_heatmap(final_results)
}

