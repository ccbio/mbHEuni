#plotting

import os
import pandas as pd
import matplotlib.pyplot as plt
import openslide
import matplotlib.patches as patches
from multiprocessing import Pool, cpu_count


svs_directory = "/data_group/cunyupeng/xiangzy/CLAM-master/DATA_DIRECTORY/"
csv_directory = "/data_group/cunyupeng/xiangzy/NEW_CLAM-master/uni_h5_csv/20bei/leidun_coords/"
output_directory = "/data_group/cunyupeng/xiangzy/NEW_CLAM-master/20bei_hpc_leidun_heatmaps/"
os.makedirs(output_directory, exist_ok=True)

cluster_colors = {
    17: "#FFB5C5",
    4: "#B9D3EE",
    8: "#1E9A97",
    15: "#99CC99",
    3: "#867892",
    12: "#F09574",
    24: "#FFCECC",
    "others": "#FFFACD" 
}


svs_files = sorted([f for f in os.listdir(svs_directory) if f.endswith('.svs')])
csv_files = set([f for f in os.listdir(csv_directory) if f.endswith('.csv')])

def process_sample(svs_file):
    sample_id = svs_file.replace("slide_", "").replace(".svs", "")
    csv_file = f"{sample_id}.csv"

    if csv_file not in csv_files:
        print(f"Warning：did find {sample_id}  CSV file，skip.")
        return

    sample_output_dir = os.path.join(output_directory, sample_id)
    os.makedirs(sample_output_dir, exist_ok=True)

    svs_path = os.path.join(svs_directory, svs_file)
    csv_path = os.path.join(csv_directory, csv_file)
    heatmap_path = os.path.join(sample_output_dir, f"{sample_id}_mutation_heatmap.pdf")
    slide = openslide.OpenSlide(svs_path)

    target_level = 1
    thumbnail = slide.read_region((0, 0), target_level, slide.level_dimensions[target_level])


    data = pd.read_csv(csv_path)

   
    source_level = 1  
    target_level = 1  

    source_dimensions = slide.level_dimensions[source_level]  
    target_dimensions = slide.level_dimensions[target_level]  

  
    scale_to_level_1_x = slide.level_dimensions[0][0] / slide.level_dimensions[1][0]
    scale_to_level_1_y = slide.level_dimensions[0][1] / slide.level_dimensions[1][1]

    data['coord_x'] /= scale_to_level_1_x
    data['coord_y'] /= scale_to_level_1_y

   
    scale_x = target_dimensions[0] / source_dimensions[0]
    scale_y = target_dimensions[1] / source_dimensions[1]

    
    data['x_scaled'] = data['coord_x'] * scale_x
    data['y_scaled'] = data['coord_y'] * scale_y

   
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(thumbnail)
    ax.axis("off")

    patch_size_scaled = 256 * scale_x

    for _, row in data.iterrows():
        x, y = row['x_scaled'], row['y_scaled']

       
        cluster_str = str(row['cluster_full']).strip()  
        cluster = int(cluster_str) if cluster_str.isdigit() else "others"


        color = cluster_colors.get(cluster, cluster_colors["others"])

        rect = patches.Rectangle((x, y), patch_size_scaled, patch_size_scaled,
                                 linewidth=0, edgecolor=None, facecolor=color, alpha=0.8)
        ax.add_patch(rect)

    legend_patches = [
        patches.Patch(color=cluster_colors[17], label="Cluster 17"),
        patches.Patch(color=cluster_colors[4], label="Cluster 4 "),
        patches.Patch(color=cluster_colors[8], label="Cluster 8"),
        patches.Patch(color=cluster_colors[15], label="Cluster 15"),
        patches.Patch(color=cluster_colors[3], label="Cluster 3"),
        patches.Patch(color=cluster_colors[12], label="Cluster 12"),
        patches.Patch(color=cluster_colors[24], label="Cluster 24"),
        patches.Patch(color=cluster_colors["others"], label="Others")
    ]

    ax.legend(handles=legend_patches,
              loc="upper left",
              fontsize=12,
              title="Clusters",
              title_fontsize=14,
              frameon=True,
              edgecolor="black",
              bbox_to_anchor=(1.02, 1),
              borderaxespad=0.)

   
    plt.savefig(heatmap_path, format='pdf', bbox_inches='tight')
    plt.close()

    print(f"Smaple {sample_id} done！")

if __name__ == "__main__":
    num_workers = 50
    with Pool(processes=num_workers) as pool:
        pool.map(process_sample, svs_files)