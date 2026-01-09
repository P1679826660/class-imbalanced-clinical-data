run_explanation <- function(model, data_pack) {
  
  print(">>> [Module 06]")
  
  set.seed(123)
  bg_data <- data_pack$train
  colnames(bg_data) <- make.names(colnames(bg_data))
  
  if(nrow(bg_data) > 200) {
    bg_data <- bg_data[sample(nrow(bg_data), 200), ]
  }
  bg_X <- bg_data[, -ncol(bg_data)] # 移除 Result
  
  explain_X <- data_pack$test_x
  colnames(explain_X) <- make.names(colnames(explain_X))
  
  pred_fun <- function(m, newdata) {
    predict(m, newdata = newdata, type = "response")
  }
  
  shap_values <- kernelshap(
    object = model,
    X = explain_X,
    bg_X = bg_X,
    pred_fun = pred_fun,
    verbose = FALSE
  )
  
  sv_raw <- shapviz(shap_values)
  
 
  target_roots <- c("Gender", "T_stage", "N_stage", "Tumor_differentiation", 
                    "Targeted_therapy", "Immunotherapy", "Hypertension", "EBV", 
                    "LDH", "NE", "LY")
  
  n_samples <- nrow(explain_X)
  n_features <- length(target_roots)
  
  shap_agg_mat <- matrix(0, nrow = n_samples, ncol = n_features)
  colnames(shap_agg_mat) <- target_roots
  
  x_agg_mat <- matrix(0, nrow = n_samples, ncol = n_features)
  colnames(x_agg_mat) <- target_roots
  
  raw_S <- get_shap_values(sv_raw)
  raw_X <- get_feature_values(sv_raw)
  
  for(i in seq_along(target_roots)) {
    root <- target_roots[i]
    
    matches <- grep(paste0("^", root), colnames(raw_S))
    
    if(length(matches) > 0) {
      if(length(matches) == 1) {
        shap_agg_mat[, i] <- raw_S[, matches]
      } else {
        shap_agg_mat[, i] <- rowSums(raw_S[, matches])
      }
      
      if(length(matches) == 1) {
        x_agg_mat[, i] <- raw_X[, matches]
      } else {
        cols_subset <- raw_X[, matches, drop=FALSE]
        weights <- seq_len(ncol(cols_subset))
        x_agg_mat[, i] <- as.matrix(cols_subset) %*% weights
      }
    }
  }
  
  sv_agg <- shapviz(shap_agg_mat, X = x_agg_mat)
  
  imp_data <- sv_importance(sv_agg, kind = "bar", show_numbers = FALSE)$data
  imp_data <- imp_data[order(-imp_data$value), ]
  
  return(list(
    shap_obj = sv_agg, 
    importance = imp_data
  ))
}