#!/usr/bin/env python3
"""Explicit temporal state for the SparseDrive detection head.

The exported graph is a frame-level state machine: the previous frame's cache
enters as explicit tensors and the refreshed cache leaves as explicit tensors.
Runtime owns the state loop, the graph owns the model.

Two upstream paths differ in sequence length, not only in values:

* with history, the temporal attention attends the 600 cached instances;
* without history (cold start) the upstream code passes ``key=None``, so the
  attention degenerates into a 900-instance self attention over the current
  query, and the value skips ``fc_before``.

A single validity mask cannot express both, since the softmax denominator
differs. The graph therefore carries an explicit ``has_history`` flag and
unifies both paths on a 900-length key, dropping the padded slots through
``key_padding_mask`` so the denominator matches the upstream path exactly.
"""

import torch
import torch.nn as nn


def gather_rows(index, tensor):
    """Gather rows of ``tensor`` along dim 1 with a [B, k] index."""
    index = index.unsqueeze(-1).expand(-1, -1, tensor.shape[-1])
    return torch.gather(tensor, 1, index)


def empty_state(bank, batch_size, device, dtype):
    """State of a cold-started frame: empty cache, history invalid."""
    num_temp = bank.num_temp_instances
    eye = torch.eye(4, device=device, dtype=dtype).expand(batch_size, 4, 4)
    return {
        "cached_feature": torch.zeros(batch_size, num_temp, bank.embed_dims, device=device, dtype=dtype),
        "cached_anchor": torch.zeros(batch_size, num_temp, bank.anchor.shape[-1], device=device, dtype=dtype),
        "confidence": torch.zeros(batch_size, num_temp, device=device, dtype=dtype),
        "mask": torch.zeros(batch_size, device=device, dtype=dtype),
        "has_history": torch.zeros(batch_size, device=device, dtype=dtype),
        "time_interval": torch.full(
            (batch_size,), bank.default_time_interval, device=device, dtype=torch.float32
        ),
        "T_global_prev": eye.clone(),
        "T_global_inv_cur": eye.clone(),
    }


def temporal_bank_get(bank, batch_size, state):
    """Explicit replacement for ``InstanceBank.get``.

    Returns the current-frame instances plus the projected historical anchor.
    The projection always runs; with an empty cache it maps zeros to zeros, so
    the cold-start path needs no separate branch.
    """
    instance_feature = bank.instance_feature[None].repeat(batch_size, 1, 1)
    anchor = bank.anchor[None].repeat(batch_size, 1, 1)

    time_interval = state["time_interval"].to(dtype=instance_feature.dtype)
    mask = state["mask"] > 0.5
    has_history = state["has_history"] > 0.5

    T_temp2cur = torch.matmul(
        state["T_global_inv_cur"].to(dtype=instance_feature.dtype),
        state["T_global_prev"].to(dtype=instance_feature.dtype),
    )
    cached_anchor = bank.anchor_handler.anchor_projection(
        state["cached_anchor"], [T_temp2cur], time_intervals=[-time_interval]
    )[0]

    used_interval = torch.where(
        torch.logical_and(time_interval != 0, mask),
        time_interval,
        time_interval.new_tensor(bank.default_time_interval),
    )
    return instance_feature, anchor, state["cached_feature"], cached_anchor, used_interval, has_history


def temporal_bank_update(bank, instance_feature, anchor, cls, state, cached_anchor):
    """Explicit replacement for ``InstanceBank.update``.

    The upstream version returns early when no cache exists. Running the merge
    unconditionally is equivalent: with an invalid mask the ``torch.where``
    keeps the current-frame instances.
    """
    confidence = cls.max(dim=-1).values
    keep = bank.num_anchor - bank.num_temp_instances
    index = torch.topk(confidence, keep, dim=1)[1]
    selected_feature = gather_rows(index, instance_feature)
    selected_anchor = gather_rows(index, anchor)
    selected_feature = torch.cat([state["cached_feature"], selected_feature], dim=1)
    selected_anchor = torch.cat([cached_anchor, selected_anchor], dim=1)

    mask = (state["mask"] > 0.5)[:, None, None]
    instance_feature = torch.where(mask, selected_feature, instance_feature)
    anchor = torch.where(mask, selected_anchor, anchor)
    confidence_prev = torch.where(
        (state["mask"] > 0.5)[:, None],
        state["confidence"],
        state["confidence"].new_zeros(()),
    )
    return instance_feature, anchor, confidence_prev


def temporal_bank_cache(bank, instance_feature, anchor, cls, confidence_prev):
    """Explicit replacement for ``InstanceBank.cache``.

    The upstream version writes the decayed confidence in place; the same
    result is built here by concatenation.
    """
    confidence = cls.max(dim=-1).values.sigmoid()
    num_temp = bank.num_temp_instances
    decayed = torch.maximum(
        confidence_prev * bank.confidence_decay,
        confidence[:, :num_temp],
    )
    confidence = torch.cat([decayed, confidence[:, num_temp:]], dim=1)
    temp_confidence = confidence

    values, index = torch.topk(confidence, num_temp, dim=1)
    cached_feature = gather_rows(index, instance_feature)
    cached_anchor = gather_rows(index, anchor)
    return values, cached_feature, cached_anchor, temp_confidence


def build_temp_attention_inputs(head, instance_feature, anchor_embed, temp_anchor_embed, has_history, state):
    """Unify the temporal attention of both upstream paths on one key length.

    With history the key is the 600 cached instances and the value is
    ``fc_before(cached_feature)``. Without history the upstream code leaves the
    key undefined, so attention falls back to the 900-instance query and the
    value is the query itself. Both are expressed here as a 900-length key:
    the history path is padded with zeros that are masked out of the softmax.
    """
    bank = head.instance_bank
    num_temp = bank.num_temp_instances
    pad = bank.num_anchor - num_temp

    history_key = torch.cat([state["cached_feature"], temp_anchor_embed], dim=-1)
    history_value = head.fc_before(state["cached_feature"])
    self_key = torch.cat([instance_feature, anchor_embed], dim=-1)

    batch_size = history_key.shape[0]
    hidden = history_key.shape[-1]
    history_key = torch.cat(
        [history_key, history_key.new_zeros(batch_size, pad, hidden)], dim=1
    )
    history_value = torch.cat(
        [history_value, history_value.new_zeros(batch_size, pad, hidden)], dim=1
    )

    flag = has_history[:, None, None]
    key_source = torch.where(flag, history_key, self_key)
    value_source = torch.where(flag, history_value, self_key)

    device = history_key.device
    valid = torch.cat(
        [
            torch.ones(batch_size, num_temp, dtype=torch.bool, device=device),
            torch.zeros(batch_size, pad, dtype=torch.bool, device=device),
        ],
        dim=1,
    )
    key_padding_mask = torch.where(
        has_history[:, None],
        ~valid,
        torch.zeros_like(valid),
    )
    return key_source, value_source, key_padding_mask


def temporal_temp_graph_model(head, index, query, key_source, value_source, key_padding_mask):
    """Temporal attention; key and value already carry their positional part."""
    out = head.layers[index](
        query, key_source, value_source, key_padding_mask=key_padding_mask
    )
    return head.fc_after(out)


def temporal_gnn_graph_model(head, index, query, value, query_pos):
    """Self attention inside the decoder.

    The key stays undefined so attention falls back to the query itself, which
    is what the upstream call does.
    """
    query = torch.cat([query, query_pos], dim=-1)
    value = head.fc_before(value)
    return head.fc_after(head.layers[index](query, None, value))


def temporal_det_head_forward(self, feature_maps, metas):
    """Detection head forward with explicit temporal state."""
    if isinstance(feature_maps, torch.Tensor):
        feature_maps = [feature_maps]
    batch_size = feature_maps[0].shape[0]

    bank = self.instance_bank
    state = metas["temporal_state"]

    (
        instance_feature,
        anchor,
        _cached_feature,
        temp_anchor,
        time_interval,
        has_history,
    ) = temporal_bank_get(bank, batch_size, state)

    anchor_embed = self.anchor_encoder(anchor)
    temp_anchor_embed = self.anchor_encoder(temp_anchor)

    prediction = []
    classification = []
    quality = []
    confidence_prev = state["confidence"]
    cls = None

    for i, op in enumerate(self.operation_order):
        if self.layers[i] is None:
            continue
        elif op == "temp_gnn":
            key_source, value_source, key_padding_mask = build_temp_attention_inputs(
                self,
                instance_feature,
                anchor_embed,
                temp_anchor_embed,
                has_history,
                state,
            )
            instance_feature = temporal_temp_graph_model(
                self,
                i,
                torch.cat([instance_feature, anchor_embed], dim=-1),
                key_source,
                value_source,
                key_padding_mask,
            )
        elif op == "gnn":
            instance_feature = temporal_gnn_graph_model(
                self, i, instance_feature, instance_feature, anchor_embed
            )
        elif op == "norm" or op == "ffn":
            instance_feature = self.layers[i](instance_feature)
        elif op == "deformable":
            instance_feature = self.layers[i](
                instance_feature, anchor, anchor_embed, feature_maps, metas
            )
        elif op == "refine":
            anchor, cls, qt = self.layers[i](
                instance_feature,
                anchor,
                anchor_embed,
                time_interval=time_interval,
                return_cls=True,
            )
            prediction.append(anchor)
            classification.append(cls)
            quality.append(qt)
            if len(prediction) == self.num_single_frame_decoder:
                instance_feature, anchor, confidence_prev = temporal_bank_update(
                    bank, instance_feature, anchor, cls, state, temp_anchor
                )
            anchor_embed = self.anchor_encoder(anchor)
            if len(prediction) > self.num_single_frame_decoder:
                temp_anchor_embed = anchor_embed[:, : bank.num_temp_instances]
        else:
            raise NotImplementedError(f"{op} is not supported.")

    output = {
        "classification": classification,
        "prediction": prediction,
        "quality": quality,
        "instance_feature": instance_feature,
        "anchor_embed": anchor_embed,
    }

    confidence, cached_feature, cached_anchor, temp_confidence = temporal_bank_cache(
        bank, instance_feature, anchor, cls, confidence_prev
    )
    output.update(
        {
            "cached_feature": cached_feature,
            "cached_anchor": cached_anchor,
            "confidence": confidence,
            "temp_confidence": temp_confidence,
        }
    )
    return output


def patch_temporal_det_head(det_head):
    """Route the detection head through the explicit-state forward."""
    from projects.mmdet3d_plugin.models.detection3d.detection3d_head import Sparse4DHead

    Sparse4DHead.forward = temporal_det_head_forward
    return ["temporal_det_head_forward"]


class TemporalDetHead(nn.Module):
    """Detection head with explicit temporal state, ready for ONNX export."""

    def __init__(self, sparse_model) -> None:
        super().__init__()
        self.sparse_model = sparse_model
        self.dtype = sparse_model.head.det_head.instance_bank.instance_feature.dtype

    def forward(
        self,
        img,
        projection_mat,
        image_wh,
        time_interval,
        mask,
        has_history,
        T_global_prev,
        T_global_inv_cur,
        cached_feature,
        cached_anchor,
        confidence,
    ):
        dtype = self.dtype
        state = {
            "cached_feature": cached_feature.to(dtype),
            "cached_anchor": cached_anchor.to(dtype),
            "confidence": confidence.to(dtype),
            "mask": mask,
            "has_history": has_history,
            "time_interval": time_interval,
            "T_global_prev": T_global_prev,
            "T_global_inv_cur": T_global_inv_cur,
        }
        metas = {
            "projection_mat": projection_mat,
            "image_wh": image_wh,
            "timestamp": None,
            "img_metas": [],
            "temporal_state": state,
        }
        feature_maps = self.sparse_model.extract_feat(img)
        det_output = self.sparse_model.head.det_head(feature_maps, metas)
        return (
            det_output["classification"][-1],
            det_output["prediction"][-1],
            det_output["quality"][-1],
            det_output["instance_feature"],
            det_output["anchor_embed"],
            det_output["cached_feature"],
            det_output["cached_anchor"],
            det_output["confidence"],
            det_output["temp_confidence"],
        )
