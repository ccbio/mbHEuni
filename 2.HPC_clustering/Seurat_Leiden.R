
## ----------------------------
## Data Preprocessing: Read CSV files and combine expression matrix
## ----------------------------

samples2 <- list.files(pattern = 'csv')  # Get all CSV filenames in current directory

library(Seurat)
library(BPCells)       # For large-scale sparse matrix handling
library(ggplot2)
library(Matrix)

# Read each CSV, transpose and standardize column names
sceList3 <- lapply(samples2, function(x) {
  folder <- paste0(x)                     # File path
  A01 <- read.csv(folder, header = TRUE, check.names = FALSE)  # Read expression data
  A01 <- t(A01)                           # Transpose matrix (genes as rows, cells as columns)
  A01 <- as.data.frame(A01)
  names(A01) <- c(paste0(gsub("features\.csv", "", x), names(A01)))  # Prefix to avoid name duplication
  return(A01)
})

# Merge all sample data
big_mat <- do.call(cbind, sceList3)

# Save as R object
saveRDS(big_mat, file = '/data_group/cunyupeng/fanjinhua/MB/he/uni_vam/MB_he_sig_uni_matrix.Rdata')

# Convert to sparse matrix
big_mat <- as.matrix(big_mat)
big_mat <- as(big_mat, "dgCMatrix")

# Save as BPCells disk format
write_matrix_dir(mat = big_mat, dir = "/data_group/cunyupeng/fanjinhua/MB/he/uni_vam/big_mat")

## ----------------------------
## Seurat Analysis Workflow (using BPCells disk matrix)
## ----------------------------

library(reticulate)  # To use Leiden algorithm from Python
reticulate::use_condaenv("new_leiden_env", required = TRUE)  # Use specified conda environment
reticulate::py_install("pandas==1.3.3", pip = TRUE)  # Install required Python packages
py_config()
leidenalg <- import("leidenalg", convert = FALSE)

# Load expression matrix from disk
brain_mat <- open_matrix_dir(dir = "/data_group/cunyupeng/fanjinhua/MB/he/uni_vam/big_mat")
brain <- CreateSeuratObject(counts = brain_mat)

# Normalize data
brain <- NormalizeData(brain)

# Identify highly variable features
brain <- FindVariableFeatures(brain, verbose = FALSE)

## ----------------------------
## Sketch Sampling Analysis (on 20,000 cells)
## ----------------------------

brain <- SketchData(object = brain, ncells = 20000, method = "Uniform", sketched.assay = "sketch")
DefaultAssay(brain) <- "sketch1"

brain <- ScaleData(brain, features = rownames(brain))
brain <- RunPCA(brain, features = rownames(brain), npcs = min(20, length(rownames(brain))))
brain <- FindNeighbors(brain, dims = 1:20)
brain <- FindClusters(brain, resolution = 1, algorithm = 4)
brain <- RunUMAP(brain, dims = 1:20, return.model = TRUE)

## ----------------------------
## Project clustering result to full dataset
## ----------------------------

options(future.globals.maxSize = 4 * 1024^3)  # Set memory limit to 4GB

brain <- ProjectData(
  object = brain,
  assay = "RNA",
  full.reduction = "pca.full",
  sketched.assay = "sketch",
  sketched.reduction = "pca",
  umap.model = "umap",
  dims = 1:20,
  refdata = list(cluster_full = "seurat_clusters")
)
# Save the Seurat object
saveRDS(brain, file = "/data_group/cunyupeng/fanjinhua/MB/he/uni_vam/brain_seurat_object.rds")
## ----------------------------
## Build Sample-HPCs Proportion Matrix (for visualization)
## ----------------------------

library(dplyr)
library(tidyr)
library(pheatmap)

sample_table <- as.data.frame(table(brain@meta.data$orig.ident, brain@meta.data$cluster_full))
names(sample_table) <- c("Samples", "celltype", "CellNumber")

sample_total <- aggregate(CellNumber ~ Samples, data = sample_table, sum)
sample_table <- merge(sample_table, sample_total, by = "Samples", suffixes = c("", "_total"))
sample_table$Proportion <- sample_table$CellNumber / sample_table$CellNumber_total
sample_table <- aggregate(Proportion ~ Samples + celltype, data = sample_table, sum)

wide_matrix <- sample_table %>%
  pivot_wider(names_from = celltype, values_from = Proportion, values_fill = list(Proportion = 0))
head(wide_matrix)

## ----------------------------
## CLR Transformation (Center Log Ratio)
## ----------------------------

percentage_df <- wide_matrix[, -1]
percentage_df[percentage_df == 0] <- 1e-8

row_sums <- rowSums(percentage_df)
print(row_sums)

clr_transform <- function(x) {
  if (any(x <= 0)) {
    stop("CLR transform requires all values to be positive")
  }
  log_x <- log(x)
  mean_log_x <- mean(log_x)
  clr_x <- log_x - mean_log_x
  return(clr_x)
}

clr_result <- t(apply(percentage_df, 1, clr_transform))


# Save CLR transformed matrix
saveRDS(clr_result, file = "/data_group/cunyupeng/fanjinhua/MB/he/uni_vam/clr_transformed_matrix.rds")

