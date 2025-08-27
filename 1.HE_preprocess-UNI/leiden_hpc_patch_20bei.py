#Extract small patch tissue blocks through coordinates
import os
import numpy as np
import pandas as pd
import openslide
from PIL import Image

svs_directory = "/data_group/cunyupeng/xiangzy/CLAM-master/DATA_DIRECTORY/"
csv_directory = "/data_group/cunyupeng/xiangzy/NEW_CLAM-master/uni_h5_csv/20bei/leidun_coords/"
output_directory = "/data_group/cunyupeng/xiangzy/NEW_CLAM-master/20bei_hpc_leidun_heatmaps/"
os.makedirs(output_directory, exist_ok=True)

def tissue_percentage(patch, threshold=200):
    gray_patch = patch.convert("L")  
    gray_np = np.array(gray_patch) 
    tissue_ratio = np.sum(gray_np < threshold) / gray_np.size 
    return tissue_ratio


def process_sample(svs_file):
    """ process SVS files, and get `cluster_full` with Patch """
    sample_id = svs_file.replace("slide_", "").replace(".svs", "")  # **去掉 "slide_"**
    csv_file = f"{sample_id}.csv"

    if csv_file not in os.listdir(csv_directory):
        print(f"{sample_id}: CSV file not found，skip to next。")
        return


    svs_path = os.path.join(svs_directory, svs_file)
    csv_path = os.path.join(csv_directory, csv_file)

    slide = openslide.OpenSlide(svs_path)

    level_0_w, level_0_h = slide.level_dimensions[0]
    level_1_w, level_1_h = slide.level_dimensions[1]
    scale_to_level_1_x = level_0_w / level_1_w
    scale_to_level_1_y = level_0_h / level_1_h

    data = pd.read_csv(csv_path)

    if not {'coord_x', 'coord_y', 'cluster_full'}.issubset(data.columns):
        print(f"{sample_id}: CSV is missing，skip to next。")
        return

    unique_clusters = data['cluster_full'].unique()

   
    for cluster in unique_clusters:
       
        filtered_data = data[data['cluster_full'] == cluster]

        if filtered_data.empty:
            print(f"{sample_id}: did find cluster {cluster} in Patch，skip。")
            continue

     
        cluster_output_dir = os.path.join(output_directory, sample_id, f"cluster_{cluster}")
        os.makedirs(cluster_output_dir, exist_ok=True)

  
        patch_size_level_1 = 256  # Patch with (256x256)
        slide_width, slide_height = level_1_w, level_1_h  # Level 1 尺寸
        saved_count = 0  

        for i, row in filtered_data.iterrows():
           
            x = int(row['coord_x'] / scale_to_level_1_x)
            y = int(row['coord_y'] / scale_to_level_1_y)
           
            if not (0 <= x < slide_width and 0 <= y < slide_height):
                print(f"{sample_id} - Cluster {cluster} - Patch ({x}, {y}) out range，skip。")
                continue

            patch = slide.read_reg((x, y), 1, (patch_size_level_1, patch_size_level_1)).convert("RGB")

            tissue_ratio = tissue_percentage(patch)

            if tissue_ratio < 0.8:
                print(f"[✗] {sample_id} - Cluster {cluster} - Patch {i + 1} ignored (Tissue: {tissue_ratio:.2%})")
                continue

            patch_filename = os.path.join(cluster_output_dir, f"{sample_id}_cluster_{cluster}_patch_{saved_count + 1}.tif")
            patch.save(patch_filename)
            saved_count += 1
            print(f"[✔] {sample_id} - Cluster {cluster}: Patch {saved_count} saved (Tissue: {tissue_ratio:.2%})")

            if saved_count >= 100:
                break

    
    slide.close()

if __name__ == "__main__":
    for svs_file in os.listdir(svs_directory):
        if svs_file.endswith('.svs'):
            process_sample(svs_file)  