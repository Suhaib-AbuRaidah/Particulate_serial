import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d
import glob
from sklearn.decomposition import PCA

def main():
    # 1. Generate a sample 3D point cloud (an elongated ellipsoid)
    files_path = glob.glob("data/Serial3/test/samples/*.npz")
    idx = np.random.randint(0, len(files_path))
    path = files_path[idx]
    data = np.load(path)
    points = data["points"]
    masks = data["point_to_bone"]
    num_parts = np.unique(masks).shape[0]
    print(f"number of parts: {num_parts}")
    colors = np.zeros_like(points)
    pca = PCA(n_components=3)
    centers_list = []
    pca_axes_list = []
    pca_variance_list = []
    o3d_coords_mesh_list = []
    for i in range(num_parts):
        mask = np.where(masks == i)[0]
        colors[mask] = np.random.rand(3)
        part = points[mask]
        pca.fit(part)
        centers_list.append(pca.mean_)
        pca_axes_list.append(pca.components_)
        pca_variance_list.append(pca.explained_variance_)
        o3d_coords_mesh = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        o3d_coords_mesh.translate(pca.mean_)
        o3d_coords_mesh.rotate(pca.components_.T, center=pca.mean_)
        o3d_coords_mesh_list.append(o3d_coords_mesh)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([pcd] + o3d_coords_mesh_list)


if __name__ == "__main__":
    main()