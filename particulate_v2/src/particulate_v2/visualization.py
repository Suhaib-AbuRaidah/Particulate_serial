from colorsys import hsv_to_rgb

import numpy as np
import open3d as o3d

from .objectives import align_parts


def target_prediction(target):
    children = np.flatnonzero(target["parents"] >= 0)
    edges = np.column_stack((target["parents"][children], children))
    lookup = np.full(len(target["parents"]), -1)
    lookup[children] = np.arange(len(children))
    joints = np.full_like(target["joints"], -1)
    positive = target["joints"] >= 0
    joints[positive] = lookup[target["joints"][positive]]
    return {
        "part_labels": target["parts"], "joint_labels": joints, "edges": edges,
        "joint_types": target["types"][children],
    }


def colored_cloud(points, normals, colors):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.normals = o3d.utility.Vector3dVector(normals)
    cloud.normalize_normals()
    cloud.colors = o3d.utility.Vector3dVector(colors)
    return cloud


def joint_mask_cloud(points, normals, values, colors):
    joints = values["joint_labels"]
    joint_colors = np.full((len(points), 3), 0.7)
    foreground = joints >= 0
    joint_colors[foreground] = colors[values["edges"][joints[foreground], 1]]
    return colored_cloud(points, normals, joint_colors)


def connection_geometries(points, normals, values, colors):
    parts = values["part_labels"]
    edges = values["edges"]
    geometries = [colored_cloud(points, normals, colors[parts])]
    if len(edges):
        centers = np.stack([points[parts == part].mean(axis=0) for part in range(len(colors))])
        connections = o3d.geometry.LineSet(
            o3d.utility.Vector3dVector(centers), o3d.utility.Vector2iVector(edges),
        )
        edge_colors = np.array([(0.1, 0.35, 0.95), (0.95, 0.48, 0.05)])  # Revolute, prismatic.
        connections.colors = o3d.utility.Vector3dVector(edge_colors[values["joint_types"]])
        geometries.append(connections)
    return geometries


def show_prediction(points, normals, prediction, target=None):
    predicted_count = len(prediction["part_scores"])
    target_count = len(target["parents"]) if target is not None else 0
    palette = np.array([
        hsv_to_rgb((part * 0.618034) % 1.0, 0.78, 0.85) for part in range(target_count + predicted_count)
    ])
    predicted_colors = np.arange(target_count, target_count + predicted_count)
    input_colors = np.full((len(points), 3), 0.7)
    input_title = "Input point cloud"
    if target is not None:
        _, intersection, rows, columns = align_parts(
            target["parts"], prediction["part_labels"], target_count, predicted_count,
        )
        matched = intersection[rows, columns] > 0
        predicted_colors[columns[matched]] = rows[matched]
        input_colors = palette[target["parts"]]
        input_title += " | Ground-truth part labels"

    part_colors = palette[predicted_colors]
    windows = [
        (input_title, [colored_cloud(points, normals, input_colors)]),
        ("Predicted part labels", [colored_cloud(points, normals, part_colors[prediction["part_labels"]])]),
    ]
    legend = " | Revolute (blue), prismatic (orange)"
    masks = [("Predicted joint masks", [joint_mask_cloud(points, normals, prediction, part_colors)])]
    # connections = [
    #     (
    #         "Predicted joint connections and types" + legend,
    #         connection_geometries(points, normals, prediction, part_colors),
    #     ),
    # ]

    if target is not None:
        reference = target_prediction(target)
        reference_colors = palette[:target_count]
        masks.append(("Ground-truth joint masks", [joint_mask_cloud(points, normals, reference, reference_colors)]))
        # connections.append((
        #     "Ground-truth joint connections and types" + legend,
        #     connection_geometries(points, normals, reference, reference_colors),
        # ))

    for title, geometries in windows + masks:
        o3d.visualization.draw_geometries(geometries, window_name=title, width=1280, height=800)
