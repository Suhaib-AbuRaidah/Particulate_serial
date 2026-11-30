import unittest

import numpy as np
import torch

from particulate_v2.data import articulation_targets
from particulate_v2.model import ArticulationModel, ModelConfig
from particulate_v2.objectives import Metrics, best_tree, decode
from particulate_v2.projection import pool_patch_features, project_points, select_four_views


class DatasetTest(unittest.TestCase):
    def test_fixed_chains_preserve_movable_joint_labels(self):
        scene = {
            "link_indices": np.array([-1, 4, 8, 9, 12]),
            "joint_indices": np.array([4, 8, 33, 12]),
            "joint_types": np.array([4, 4, 1, 4]),
            "joint_parent_link_indices": np.array([-1, 4, 8, 9]),
            "joint_child_link_indices": np.array([4, 8, 9, 12]),
            "mesh_point_link_labels": np.array([-1, 4, 8, 9, 12]),
            "mesh_point_joint_labels": np.array([0, 17, 0, 0, 17]),
        }
        metadata = {"joint_segmentation": {
            "non_joint_label": 0, "instances": [{"label": 17, "joint_index": 33}],
        }}
        target = articulation_targets(scene, metadata)
        np.testing.assert_array_equal(target["parts"], [0, 0, 0, 1, 1])
        np.testing.assert_array_equal(target["parents"], [-1, 0])
        np.testing.assert_array_equal(target["types"], [-1, 1])
        np.testing.assert_array_equal(target["joints"], [-1, 1, -1, -1, 1])


class ProjectionTest(unittest.TestCase):
    def test_selector_starts_with_biggest_mask_and_wraps_azimuth(self):
        azimuth = np.array([350, 35, 80, 125, 170, 215, 260, 305])
        masks = np.zeros((8, 2, 2), dtype=bool)
        masks[0, 0, 0] = True
        masks[7] = True
        np.testing.assert_array_equal(select_four_views(masks, azimuth), [7, 3, 1, 5])

    def test_depth_gate_and_pooling_ignore_unseen_views(self):
        points = np.array([[0, 0, 1], [0, 0, 2], [0, 0, -1], [3, 0, 1]], dtype=np.float32)
        depth = np.ones((4, 2, 2), dtype=np.float32)
        valid = np.ones_like(depth, dtype=bool)
        valid[2:] = False
        coordinates, visible = project_points(
            points, np.eye(3), np.repeat(np.eye(4)[None], 4, axis=0), depth, valid, 0.005,
        )
        self.assertEqual(visible.sum(), 2)
        grids = np.repeat(np.array([1, 3, 5, 7], dtype=np.float16), 4).reshape(4, 2, 2, 1)
        features, seen = pool_patch_features(grids, coordinates, visible)
        np.testing.assert_array_equal(seen, [True, False, False, False])
        np.testing.assert_array_equal(features[:, 0], [2, 0, 0, 0])


class ModelTest(unittest.TestCase):
    def test_input_tokens_zero_only_image_channels_for_unseen_points(self):
        model = ArticulationModel(ModelConfig(image_dim=8, layers=1, queries=2))
        xyz, normals = torch.randn(1, 3, 3), torch.randn(1, 3, 3)
        tokens = model.point_tokens(
            xyz, normals, torch.randn(1, 3, 448), torch.randn(1, 3, 8), torch.tensor([[True, False, True]]),
        )
        self.assertEqual(tokens.shape, (1, 3, 1024))
        self.assertEqual(torch.count_nonzero(tokens[0, 1, 768:]).item(), 0)
        self.assertGreater(torch.count_nonzero(tokens[0, 1, :768]).item(), 0)

    def test_tree_scores_with_a_cycle_decode_to_single_root(self):
        scores = np.array([[-np.inf, 5, 0, 9], [5, -np.inf, 0, 0], [0, 9, -np.inf, 0]])
        root, edges = best_tree(scores)
        self.assertEqual(root, 0)
        np.testing.assert_array_equal(edges, [[0, 1], [1, 2]])

    def test_joint_masks_and_metrics_align_with_predicted_edges(self):
        outputs = {
            "parts": torch.tensor([[[5.0, 0.0], [5.0, 0.0], [0.0, 5.0]]]),
            "present": torch.ones((1, 2)),
            "parents": torch.tensor([[[-torch.inf, 0.0, 5.0], [5.0, -torch.inf, 0.0]]]),
            "types": torch.tensor([[[[0.0, 0.0], [0.0, 0.0]], [[0.0, 5.0], [0.0, 0.0]]]]),
            "joints": torch.tensor([[[9.0, 0.0, 5.0], [9.0, 5.0, 0.0], [0.0, 5.0, 0.0]]]),
        }
        prediction = decode(outputs)
        np.testing.assert_array_equal(prediction["joint_labels"], [-1, 0, 0])
        target = {
            "parts": torch.tensor([1, 1, 0]), "parents": torch.tensor([1, -1]),
            "types": torch.tensor([1, -1]), "joints": torch.tensor([-1, 0, 0]),
            "annotated": torch.tensor([True, False]),
        }
        metrics = Metrics()
        metrics.update(prediction, target)
        for key, score in metrics.summary().items():
            self.assertEqual(score, 1, key)

    def test_segmentation_accuracy_counts_aligned_points_and_joint_background(self):
        prediction = {
            "part_labels": np.array([1, 1, 0, 0, 0, 0]),
            "part_scores": np.ones(2),
            "root_part": np.array(1),
            "edges": np.array([[1, 0]]),
            "joint_types": np.array([0]),
            "joint_labels": np.array([0, 0, -1, -1, -1, -1]),
        }
        target = {
            "parts": torch.tensor([0, 0, 0, 1, 1, 1]),
            "parents": torch.tensor([-1, 0]),
            "types": torch.tensor([-1, 1]),
            "joints": torch.tensor([-1, 1, -1, -1, 1, -1]),
            "annotated": torch.tensor([False, True]),
        }
        metrics = Metrics()
        scores = Metrics.summarize(metrics.update(prediction, target))
        self.assertAlmostEqual(scores["part_accuracy"], 5 / 6)
        self.assertAlmostEqual(scores["joint_accuracy"], 4 / 6)
        self.assertEqual(scores["joint_type_accuracy_on_matched_edges"], 0)

        no_joints = {
            "part_labels": np.zeros(2, dtype=np.int64), "part_scores": np.ones(1),
            "root_part": np.array(0), "edges": np.empty((0, 2), dtype=np.int64),
            "joint_types": np.empty(0, dtype=np.int64), "joint_labels": np.full(2, -1),
        }
        metrics.update(no_joints, {
            "parts": torch.zeros(2, dtype=torch.long), "parents": torch.tensor([-1]),
            "types": torch.tensor([-1]), "joints": torch.full((2,), -1), "annotated": torch.tensor([False]),
        })
        self.assertAlmostEqual(metrics.summary()["part_accuracy"], 7 / 8)
        self.assertAlmostEqual(metrics.summary()["joint_accuracy"], 6 / 8)
        self.assertEqual(metrics.summary()["root_accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
