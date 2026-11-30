from collections import Counter

import networkx as nx
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F


@torch.no_grad()
def match_parts(logits, labels, count):
    if count > logits.shape[-1]:
        raise ValueError(f"Scene has {count} rigid parts but model has only {logits.shape[-1]} query slots")
    truth = F.one_hot(labels, count).to(torch.float32)
    log_prob = logits.detach().float().log_softmax(dim=-1)
    prob = log_prob.exp()
    overlap = truth.T @ prob
    target_sizes = truth.sum(dim=0)
    dice = (2 * overlap + 1) / (target_sizes[:, None] + prob.sum(dim=0)[None, :] + 1)
    cost = -(truth.T @ log_prob) / target_sizes[:, None].clamp_min(1) + 1 - dice
    _, columns = linear_sum_assignment(cost.cpu().numpy())
    return torch.as_tensor(columns, device=logits.device, dtype=torch.long)


def dice_loss(logits, labels, classes):
    probabilities = logits.softmax(dim=-1)[:, :classes]
    targets = F.one_hot(labels, logits.shape[-1])[:, :classes].float()
    intersection = (probabilities * targets).sum(dim=0)
    return (1 - (2 * intersection + 1) / (probabilities.sum(dim=0) + targets.sum(dim=0) + 1)).mean()


def compute_losses(outputs, targets):
    per_scene = []
    for index, target in enumerate(targets):
        parts, joints = target["parts"], target["joints"]
        parents, types = target["parents"], target["types"]
        annotated = target["annotated"]
        predicted_parts = outputs["parts"][index].float()
        slots = predicted_parts.shape[-1]
        assigned = match_parts(predicted_parts, parts, len(parents))
        part_loss = F.cross_entropy(predicted_parts, assigned[parts])
        # Restrict Dice to matched slots; the cross-entropy also penalizes unused slots.
        part_loss = part_loss + dice_loss(predicted_parts[:, assigned], parts, len(parents))
        present = torch.zeros_like(outputs["present"][index], dtype=torch.float32)
        present[assigned] = 1
        presence_loss = F.binary_cross_entropy_with_logits(outputs["present"][index].float(), present)

        child_mask = parents >= 0
        parent_slots = torch.full_like(parents, slots)
        parent_slots[child_mask] = assigned[parents[child_mask]]
        parent_loss = F.cross_entropy(outputs["parents"][index, assigned].float(), parent_slots)
        type_logits = outputs["types"][index, assigned[child_mask], parent_slots[child_mask]].float()
        type_loss = F.cross_entropy(type_logits, types[child_mask]) if child_mask.any() else type_logits.sum()

        num_masks = int(annotated.sum())
        joint_lookup = torch.full_like(parents, num_masks)
        joint_lookup[annotated] = torch.arange(num_masks, device=parts.device)
        joint_target = torch.full_like(joints, num_masks)
        mask = joints >= 0
        joint_target[mask] = joint_lookup[joints[mask]]
        columns = torch.cat([assigned[annotated], assigned.new_tensor([slots])])
        joint_logits = outputs["joints"][index][:, columns].float()
        # Small joint regions receive more weight without putting the entire loss on rare points.
        weights = torch.bincount(joint_target, minlength=len(columns)).float().clamp_min(1).rsqrt()
        joint_loss = F.cross_entropy(joint_logits, joint_target, weight=weights)
        if num_masks:
            joint_loss = joint_loss + dice_loss(joint_logits, joint_target, num_masks)
        per_scene.append({
            "part_masks": part_loss, "part_presence": presence_loss,
            "connections": parent_loss, "joint_types": type_loss, "joint_masks": joint_loss,
        })
    return {name: torch.stack([sample[name] for sample in per_scene]).mean() for name in per_scene[0]}


def best_tree(parent_scores):
    """Select a single root and a maximum-weight set of directed connections."""
    count = len(parent_scores)
    if count == 1:
        return 0, np.empty((0, 2), dtype=np.int64)
    best_score = -np.inf
    for root in range(count):
        graph = nx.DiGraph()
        graph.add_nodes_from(range(count))
        for child in range(count):
            if child != root:
                graph.add_weighted_edges_from(
                    (parent, child, float(parent_scores[child, parent]))
                    for parent in range(count) if parent != child
                )
        tree = nx.maximum_spanning_arborescence(graph)
        score = parent_scores[root, -1] + tree.size(weight="weight")
        if score > best_score:
            best_score = score
            best_root = root
            best_edges = sorted(tree.edges, key=lambda edge: edge[1])
    return best_root, np.asarray(best_edges, dtype=np.int64)


@torch.no_grad()
def decode(outputs, index=0, presence_threshold=0.5):
    logits = outputs["parts"][index].float()
    presence = outputs["present"][index].float().sigmoid()
    active = (presence >= presence_threshold).nonzero().flatten()
    if not len(active):
        active = presence.argmax().reshape(1)
    # Export only parts supported by at least one sampled point.
    used = logits[:, active].argmax(dim=-1).unique()
    active = active[used]
    part_labels = logits[:, active].argmax(dim=-1).cpu().numpy()
    parents = outputs["parents"][index].float()[active]
    parents = torch.cat([parents[:, active], parents[:, -1:]], dim=1).cpu().numpy()
    root, edges = best_tree(parents)
    parent, child = torch.as_tensor(edges, device=active.device).T
    types = outputs["types"][index, active[child], active[parent]].argmax(dim=-1).cpu().numpy()
    joint_scores = outputs["joints"][index].float()
    masks = torch.cat([joint_scores[:, active[child]], joint_scores[:, -1:]], dim=-1)
    joint_labels = masks.argmax(dim=-1).cpu().numpy()
    joint_labels[joint_labels == len(edges)] = -1
    return {
        "part_labels": part_labels, "joint_labels": joint_labels,
        "edges": edges, "joint_types": types, "root_part": np.asarray(root, dtype=np.int64),
        "part_scores": presence[active].cpu().numpy(),
    }


def align_parts(parts, predicted_parts, part_count, predicted_count):
    counts = np.bincount(parts * predicted_count + predicted_parts, minlength=part_count * predicted_count)
    intersection = counts.reshape(part_count, predicted_count)
    union = intersection.sum(axis=0)[None, :] + intersection.sum(axis=1)[:, None] - intersection
    iou = intersection / union
    rows, columns = linear_sum_assignment(iou, maximize=True)
    return iou, intersection, rows, columns


class Metrics:
    def __init__(self):
        self.totals = Counter()

    def update(self, prediction, target):
        totals = Counter(scenes=1)
        parts = target["parts"].cpu().numpy()
        expected_joints = target["joints"].cpu().numpy()
        parents = target["parents"].cpu().numpy()
        types = target["types"].cpu().numpy()
        annotated = target["annotated"].cpu().numpy()
        predicted_parts = prediction["part_labels"]
        predicted_count = len(prediction["part_scores"])
        iou, intersection, rows, columns = align_parts(parts, predicted_parts, len(parents), predicted_count)
        totals["part_iou"] = iou[rows, columns].sum() / max(iou.shape)
        totals["part_points_correct"] = int(intersection[rows, columns].sum())
        totals["points"] = len(parts)
        mapping = {column: row for row, column in zip(rows, columns) if intersection[row, column]}
        totals["root_correct"] = int(mapping.get(prediction["root_part"].item()) == np.flatnonzero(parents < 0)[0])

        joint_iou = 0.0
        edges = prediction["edges"]
        predicted_joints = prediction["joint_labels"]
        pred_fg, true_fg = predicted_joints >= 0, expected_joints >= 0
        totals["joint_points_correct"] = int((~pred_fg & ~true_fg).sum())
        totals["predicted_edges"] = len(edges)
        totals["target_edges"] = int((parents >= 0).sum())
        for slot, (parent, child) in enumerate(edges):
            mapped_child = mapping.get(child, -1)
            mapped_parent = mapping.get(parent, -1)
            if mapped_child < 0 or mapped_parent < 0 or parents[mapped_child] != mapped_parent:
                continue
            totals["correct_edges"] += 1
            totals["correct_types"] += int(prediction["joint_types"][slot] == types[mapped_child])
            if annotated[mapped_child]:
                pred = predicted_joints == slot
                truth = expected_joints == mapped_child
                joint_intersection = int((pred & truth).sum())
                joint_iou += joint_intersection / (pred | truth).sum()
                totals["joint_points_correct"] += joint_intersection
        denominator = max(int(annotated.sum()), len(edges))
        if denominator:
            totals["joint_iou"] = joint_iou / denominator
            totals["scenes_with_joints"] = 1
        totals["joint_fg_intersection"] = int((pred_fg & true_fg).sum())
        totals["joint_fg_union"] = int((pred_fg | true_fg).sum())
        self.totals.update(totals)
        return totals

    def summary(self):
        return self.summarize(self.totals)

    @staticmethod
    def summarize(totals):
        def ratio(numerator, denominator):
            return float(numerator / denominator) if denominator else 0.0

        return {
            "scenes": totals["scenes"],
            "part_miou": ratio(totals["part_iou"], totals["scenes"]),
            "part_accuracy": ratio(totals["part_points_correct"], totals["points"]),
            "joint_miou": ratio(totals["joint_iou"], totals["scenes_with_joints"]),
            "joint_accuracy": ratio(totals["joint_points_correct"], totals["points"]),
            "joint_foreground_iou": ratio(totals["joint_fg_intersection"], totals["joint_fg_union"]),
            "root_accuracy": ratio(totals["root_correct"], totals["scenes"]),
            "edge_precision": ratio(totals["correct_edges"], totals["predicted_edges"]),
            "edge_recall": ratio(totals["correct_edges"], totals["target_edges"]),
            "edge_f1": ratio(2 * totals["correct_edges"], totals["predicted_edges"] + totals["target_edges"]),
            "joint_type_accuracy_on_matched_edges": ratio(totals["correct_types"], totals["correct_edges"]),
            "typed_edge_f1": ratio(2 * totals["correct_types"], totals["predicted_edges"] + totals["target_edges"]),
        }
