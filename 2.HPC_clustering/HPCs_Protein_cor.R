library(compositions)

# Load cluster data and protein data
cluster_data <- readRDS("uni_new_bili.Rdata")
protein_data <- readRDS('protein_log.Rdata')

# Select specific columns from cluster data for analysis
cluster_data_X <- cluster_data[, c("Samples", "27")]

# Merge cluster data with protein data by sample ID
merged <- merge(cluster_data_X, protein_data, by = "Samples")

# Remove the "Samples" column after merging
merged <- subset(merged, select = -Samples)

# Initialize a dataframe to store significant correlation results
significant_results <- data.frame(
  Variable = character(),
  Correlation = numeric(),
  P_Value = numeric(),
  stringsAsFactors = FALSE
)

# Calculate Spearman correlation coefficients and p-values against column "27"
# Only store results where p-value < 0.05
for (i in 3:(ncol(merged) - 1)) {
  current_column_name <- colnames(merged)[i]  # Current column name
  test_result <- cor.test(merged[[current_column_name]], merged[["27"]], method = "spearman")
  
  if (test_result$p.value < 0.05) {
    significant_results <- rbind(significant_results, data.frame(
      Variable = current_column_name,
      Correlation = test_result$estimate,
      P_Value = test_result$p.value
    ))
  }
}

# Save the significant correlation results to CSV
write.csv(significant_results, file = "significant_correlation_results.csv", row.names = FALSE)
