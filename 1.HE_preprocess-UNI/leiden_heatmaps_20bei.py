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

fixed_colors = [
    '#CD7054', '#8B6969', '#607B8B', '#8B814C', '#8B5742',
    '#36648B', '#838B83', '#FFB5C5', '#B9D3EE', '#FFF8DC',
    '#A6739B', '#EEC9E5', '#D0D1CA', '#B3AE64', '#D8AB6A',
    '#FFCECC', '#87A048', '#1E9A97', '#978563', '#B29060',
    '#B3B0CE', '#BB573D', '#F36D60', '#FFC180', '#536D51',
    '#FA9F48', '#DA70D6', '#7B68EE', '#5F9EA0', '#7DB097'
]
cluster_to_color = {cluster: fixed_colors[cluster] for cluster in range(30)}
svs_files = sorted([f for f in os.listdir(svs_directory) if f.endswith('.svs')])
csv_files = set([f for f in os.listdir(csv_directory) if f.endswith('.csv')])
def process_sample(svs_file):
    sample_id = svs_file.replace("slide_", "").replace(".svs", "")
    csv_file = f"{sample_id}.csv"

    if csv_file not in csv_files:
        print(f"警告：未找到 {sample_id} 的 CSV 文件，跳过。")
        return

   
    sample_output_dir = os.path.join(output_directory, sample_id)
    os.makedirs(sample_output_dir, exist_ok=True)

   
    svs_path = os.path.join(svs_directory, svs_file)
    csv_path = os.path.join(csv_directory, csv_file)
    heatmap_path = os.path.join(sample_output_dir, f"{sample_id}_heatmap.tif")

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

    top_15_clusters = data['cluster_full'].value_counts().nlargest(10).index.tolist()

    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(thumbnail)
    ax.axis("off")

    patch_size_scaled = 256 * scale_x

    for _, row in data.iterrows():
        x, y = row['x_scaled'], row['y_scaled']
        cluster = row['cluster_full']
        color = cluster_to_color.get(cluster, "#000000")

        rect = patches.Rectangle((x, y), patch_size_scaled, patch_size_scaled,
                                 linewidth=0, edgecolor=None, facecolor=color, alpha=0.8)
        ax.add_patch(rect)

    legend_patches = []
    for cluster in top_15_clusters:
        color = cluster_to_color.get(cluster, "#000000")
        legend_patches.append(patches.Patch(color=color, label=f"Cluster {cluster}"))


    ax.legend(handles=legend_patches,
              loc="upper left",
              fontsize=12,
              title="Top 10 Clusters",
              title_fontsize=14,
              frameon=True,
              edgecolor="black",
              bbox_to_anchor=(1.02, 1),
              borderaxespad=0.)  # **put fig to right outer **

    plt.savefig(heatmap_path, dpi=300, format='tif', bbox_inches='tight')
    plt.close()

    print(f"sample {sample_id} done！")

if __name__ == "__main__":
    num_workers = 50
    with Pool(processes=num_workers) as pool:
        pool.map(process_sample, svs_files)