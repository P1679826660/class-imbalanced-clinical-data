
run_preprocess <- function(file_path) {
  
  if(!file.exists(file_path)) {
    stop(paste("stop", file_path))
  }
  
  log <- read.csv(file = file_path, header = TRUE)
  
  # ------------------------------------------------
  log$Result <- factor(log$Result, levels = c(0,1), labels = c('No','Yes'))
  
  vars_cols <- c("Gender", "Smoking", "Drinking", "Targeted_therapy", 
                 "Immunotherapy", "Hypertension", "Diabetes", "Hepatitis_B", 
                 "Tumor_history", "EBV")
  log[vars_cols] <- lapply(log[vars_cols], function(x) {
    factor(x, levels = c(0,1), labels = c('No','Yes'))
  })
  
  log$T_stage <- factor(log$T_stage, levels = c(0,1), labels = c('T1/2','T3/4'))
  log$N_stage <- factor(log$N_stage, levels = c(0,1), labels = c('N0/1','N2/3'))
  log$Tumor_differentiation <- factor(log$Tumor_differentiation, 
                                      levels = c(0,1), 
                                      labels = c('Undifferentiated','Differentiated'))
  
  multi_vars <- c("CKpan", "P40", "P16", "P63", "EGFR", "EBER")
  log[multi_vars] <- lapply(log[multi_vars], function(x) {
    factor(x, levels = c(0,1,2), labels = c('Negative','Partially_positive','Positive'))
  })
  
  scale_vars <- c("Age", "BMI", "ALT", "AST", "ALB", "GLOB", "BUN", "CREA", 
                  "LDH", "WBC", "HGB", "PLT", "NE", "LY")
  
  for(var in scale_vars) {
    if(var %in% names(log)) {
      log[[paste0(var, "_scaled")]] <- scale(log[[var]])[, 1]
    }
  }
  
  return(log)
}