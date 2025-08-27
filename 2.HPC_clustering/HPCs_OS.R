## ----------------------------
## Load CLR transformed HPCs data
## ----------------------------

clr_result <- readRDS("clr_result.rds")  # Load previously saved CLR transformed data

library(survival)
library(forestplot)
library(broom)
library(dplyr)

## ----------------------------
## Univariate Cox Analysis on HPCs
## ----------------------------

# Convert CLR matrix to data frame, keep sample names as a column
expr_df <- as.data.frame(clr_result)
expr_df$Samples <- rownames(expr_df)

# Find common samples between survival data and expression data
common_samples <- intersect(os$pahtID, expr_df$Samples)

# Filter survival and expression data to keep only common samples
os_filtered <- os[os$pathID %in% common_samples, ]
expr_filtered <- expr_df[expr_df$Samples %in% common_samples, ]

# Merge filtered survival and expression data by sample ID
merged_df <- merge(os_filtered, expr_filtered, by.x = "pathID", by.y = "Samples")

# Rename survival status and time columns
colnames(merged_df)[which(colnames(merged_df) == "status")] <- "status"
colnames(merged_df)[which(colnames(merged_df) == "OS")] <- "OS"

# Save merged data for checkpoint
saveRDS(merged_df, file = "merged_survival_expression.rds")

# Set p-value filter threshold (can be changed to 0.05)
pfilter <- 1

# Select expression columns (from 4th column onward)
expr_cols <- colnames(merged_df)[4:ncol(merged_df)]

# Perform univariate Cox regression for each gene
results_list <- lapply(expr_cols, function(gene) {
  if (is.numeric(merged_df[[gene]])) {
    model <- coxph(Surv(OS, status) ~ merged_df[[gene]], data = merged_df)
    s <- summary(model)
    p <- round(s$coefficients[, 5], 3)
    if (p < pfilter) {
      return(data.frame(
        gene = gene,
        HR = signif(s$coefficients[, 2], 2),
        low = signif(s$conf.int[, 3], 2),
        high = signif(s$conf.int[, 4], 2),
        pvalue = p
      ))
    }
  }
  return(NULL)
})

# Combine results into one data frame
results_df <- do.call(rbind, results_list)

# Save univariate Cox results for checkpoint
saveRDS(results_df, file = "univariate_cox_results.rds")

# Sort results by p-value ascending
res_mul_cox <- results_df[order(results_df$pvalue), ]

# Add significance star to p-values below 0.05
res_mul_cox$P.value <- ifelse(res_mul_cox$pvalue < 0.05, paste0(res_mul_cox$pvalue, "*"), res_mul_cox$pvalue)

# Combine HR and confidence interval into one column
res_mul_cox$`HR (95%CI)` <- paste0(res_mul_cox$HR, "(", res_mul_cox$low, "-", res_mul_cox$high, ")")

# Add header row
ti <- c("HCPs", NA, NA, NA, "P.value", "HR (95%CI)")
res_mul_cox <- rbind(ti, res_mul_cox)

# Plot univariate Cox regression forest plot
fig <- forestplot(
  res_mul_cox[, c(1, 6, 7)],      # Columns for variable name, P-value, HR(CI)
  mean = res_mul_cox$HR,         # Hazard ratio
  lower = res_mul_cox$low,       # Lower 95% CI
  upper = res_mul_cox$high,      # Upper 95% CI
  zero = 1,                      # Reference line at 1
  boxsize = 0.3,                 # Box size
  graph.pos = 2,                 # Graph position column
  hrzl_lines = list(             # Horizontal line styles
    "1" = gpar(lty = 1, lwd = 2),
    "2" = gpar(lty = 2),
    "56" = gpar(lwd = 2, lty = 1, columns = c(1:4))  # Adjust row number as needed
  ),
  graphwidth = unit(.2, "npc"),
  xticks = c(0.5, 1, 1.2, 1.5),
  txt_gp = fpTxtGp(
    label = gpar(cex = 1),
    ticks = gpar(cex = 1),
    xlab = gpar(cex = 1),
    title = gpar(cex = 1.2)
  ),
  lwd.zero = 1,
  lwd.ci = 1.5,
  lty.ci = 1.5,
  clip = c(0.1, 2.5),
  ineheight = unit(8, 'mm'),
  line.margin = unit(8, 'mm'),
  colgap = unit(6, 'mm'),
  fn.ci_norm = "fpDrawDiamondCI",
  title = "Univariate Cox Regression Forest Plot",
  col = fpColors(
    box = "red",
    lines = "blue4",
    zero = "black"
  )
)

# Save forest plot to PDF
pdf('HCPs_SURV.pdf', height = 12, width = 15)
fig
dev.off()

## ----------------------------
## Multivariate Cox Regression Analysis
## ----------------------------

# Replace variable names with your selected covariates
covariate_names <- c("C27", "C21", "C19")

# Build Cox model formula string
formula <- as.formula(paste("Surv(OS, status) ~", paste(covariate_names, collapse = " + ")))

# Fit multivariate Cox regression model
cox_model <- coxph(formula, data = df)

# Tidy model output
cox_results <- tidy(cox_model)

# Calculate HR, 95% CI, and combine into one column
cox_results <- cox_results %>%
  mutate(
    HR = round(exp(estimate), 2),
    lower = round(exp(estimate - 1.96 * std.error), 2),
    upper = round(exp(estimate + 1.96 * std.error), 2),
    `HR (95%CI)` = paste0(HR, "(", lower, "-", upper, ")")
  )

# Sort by p-value and add significance stars
cox_results <- cox_results[order(cox_results$p.value), ]
cox_results <- cox_results %>%
  mutate(p.value = ifelse(p.value < 0.05, paste0(round(p.value, 3), "*"), round(p.value, 3)))

# Reconfirm HR(95%CI) column
cox_results$`HR (95%CI)` <- paste0(cox_results$HR, "(", cox_results$lower, "-", cox_results$upper, ")")

# Add header row (adjust column number to match cox_results)
ti <- c("HCPs", NA, NA, NA, "P.value", NA, NA, NA, "HR (95%CI)")
cox_results <- rbind(ti, cox_results)

# Plot multivariate Cox regression forest plot
fig <- forestplot(
  cox_results[, c(1, 5, 9)],
  mean = cox_results$HR,
  lower = cox_results$lower,
  upper = cox_results$upper,
  zero = 1,
  boxsize = 0.3,
  graph.pos = 2,
  hrzl_lines = list(
    "1" = gpar(lty = 1, lwd = 2),
    "2" = gpar(lty = 2),
    "5" = gpar(lwd = 2, lty = 1, columns = c(1:4))
  ),
  graphwidth = unit(.2, "npc"),
  xticks = c(0.8, 1, 1.2),
  txt_gp = fpTxtGp(
    label = gpar(cex = 1),
    ticks = gpar(cex = 1),
    xlab = gpar(cex = 1),
    title = gpar(cex = 1.2)
  ),
  lwd.zero = 1,
  lwd.ci = 1.5,
  lty.ci = 1.5,
  clip = c(0.1, 2.5),
  ineheight = unit(8, 'mm'),
  line.margin = unit(8, 'mm'),
  colgap = unit(6, 'mm'),
  fn.ci_norm = "fpDrawDiamondCI",
  title = "Multivariate Cox Regression Forest Plot",
  col = fpColors(
    box = "red",
    lines = "blue4",
    zero = "black"
  )
)

# Save multivariate forest plot to PDF
pdf('HCPs_SURV_duo.pdf', height = 3, width = 6)
fig
dev.off()
