#!/usr/bin/env python3
"""Minimal GR00T policy inference demo.

This script loads one timestep from a LeRobot-format demo dataset,
feeds it to Gr00tPolicy, and prints the predicted action chunk.

Example:
    python examples/minimal_gr00t_demo.py \
        --model-path nvidia/GR00T-N1.6-3B \
        --dataset-path demo_data/gr1.PickNPlace \
        --embodiment-tag GR1 \
        --device cuda:0
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gr00t.data.types import MessageType
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a minimal GR00T policy demo on one dataset timestep")
    parser.add_argument("--model-path", required=True, help="HF model repo or local checkpoint path")
    parser.add_argument("--dataset-path", default="demo_data/gr1.PickNPlace", help="LeRobot dataset path")
    parser.add_argument("--embodiment-tag", default="GR1", help="EmbodimentTag enum name, e.g. GR1")
    parser.add_argument("--device", default="cuda:0", help="Inference device, e.g. cuda:0 or cpu")
    parser.add_argument(
        "--video-backend",
        default="opencv",
        choices=("ffmpeg", "opencv", "decord", "torchcodec", "torchvision_av"),
        help="Video decoding backend for dataset loading",
    )
    parser.add_argument("--traj-id", type=int, default=0, help="Trajectory index")
    parser.add_argument("--step", type=int, default=0, help="Step index within trajectory")
    parser.add_argument(
        "--task-text",
        default="",
        help="Optional language task override (replaces dataset language text for this sample)",
    )
    parser.add_argument(
        "--dump-tokenized",
        action="store_true",
        help="Dump tokenized model input tensor shapes before inference",
    )
    parser.add_argument(
        "--dump-system-inputs",
        action="store_true",
        help="Dump assembled tensor shapes for system1(backbone) and system2(action-head) inputs",
    )
    parser.add_argument("--save-json", default="", help="Optional output file for action JSON")
    parser.add_argument("--strict", action="store_true", help="Enable strict policy input/output checks")
    return parser.parse_args()


def _build_observation(step_data: Any, language_key: str) -> dict[str, Any]:
    observation: dict[str, Any] = {"video": {}, "state": {}, "language": {}}

    for key, frames in step_data.images.items():
        # frames is list[T] of HWC uint8 images; policy expects (B, T, H, W, C)
        observation["video"][key] = np.stack(frames, axis=0)[None, :]

    for key, state in step_data.states.items():
        # state is (T, D); policy expects (B, T, D)
        observation["state"][key] = np.asarray(state, dtype=np.float32)[None, :]

    observation["language"][language_key] = [[step_data.text]]
    return observation


def _jsonify_action(action: dict[str, np.ndarray]) -> dict[str, Any]:
    return {k: v.tolist() for k, v in action.items()}


def _resolve_video_paths(
    loader: LeRobotEpisodeLoader, modality_configs: dict[str, Any], episode_index: int
) -> dict[str, Path]:
    video_paths: dict[str, Path] = {}
    if not loader.video_path_pattern or "video" not in modality_configs:
        return video_paths

    chunk_idx = episode_index // int(loader.chunk_size)
    for image_key in modality_configs["video"].modality_keys:
        original_key = loader.modality_meta["video"][image_key].get(
            "original_key", f"observation.images.{image_key}"
        )
        video_filename = loader.video_path_pattern.format(
            episode_chunk=chunk_idx, video_key=original_key, episode_index=episode_index
        )
        video_paths[image_key] = loader.dataset_path / video_filename
    return video_paths


def _print_input_dump(
    *,
    video_paths: dict[str, Path],
    observation: dict[str, Any],
    language_key: str,
    text_input: str,
) -> None:
    print("=== GR00T Demo Inputs ===")
    print(f"Text input ({language_key}): {text_input}")
    print("Video paths:")
    if video_paths:
        for key, path in video_paths.items():
            print(f"  - {key}: {path.as_posix()}")
    else:
        print("  - (none)")

    print("Input tensor shapes:")
    for key, value in observation["video"].items():
        print(f"  - video.{key}: {tuple(value.shape)}")
    for key, value in observation["state"].items():
        print(f"  - state.{key}: {tuple(value.shape)}")
    for key, value in observation["language"].items():
        b = len(value)
        t = len(value[0]) if b > 0 else 0
        print(f"  - language.{key}: ({b}, {t})")


def _dump_tokenized_shapes(policy: Gr00tPolicy, observation: dict[str, Any]) -> None:
    unbatched_observations = policy._unbatch_observation(observation)
    processed_inputs = []
    for obs in unbatched_observations:
        vla_step_data = policy._to_vla_step_data(obs)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
        processed_inputs.append(policy.processor(messages))

    collated_inputs = policy.collate_fn(processed_inputs)
    inputs = collated_inputs["inputs"]

    print("=== Assembly Trace ===")
    print("observation -> processor(messages) -> collate_fn -> model.prepare_input")
    print("processor(messages) output keys:")
    for key in sorted(processed_inputs[0].keys()):
        value = processed_inputs[0][key]
        shape = tuple(value.shape) if hasattr(value, "shape") else "(n/a)"
        dtype = str(value.dtype) if hasattr(value, "dtype") else type(value).__name__
        print(f"  - {key}: shape={shape}, dtype={dtype}")

    print("Collated tensors (input to Gr00tN1d6.prepare_input):")
    for key, value in inputs.items():
        shape = tuple(value.shape) if hasattr(value, "shape") else "(n/a)"
        dtype = str(value.dtype) if hasattr(value, "dtype") else type(value).__name__
        print(f"  - {key}: shape={shape}, dtype={dtype}")

    model_inputs = copy.deepcopy(inputs)
    backbone_inputs, action_inputs = policy.model.prepare_input(model_inputs)

    print("System1 (Vision-Language Backbone) raw prepared inputs:")
    for key, value in sorted(backbone_inputs.items()):
        shape = tuple(value.shape) if hasattr(value, "shape") else "(n/a)"
        dtype = str(value.dtype) if hasattr(value, "dtype") else type(value).__name__
        print(f"  - {key}: shape={shape}, dtype={dtype}")

    print("System2 (Diffusion Action Head) raw prepared inputs:")
    for key, value in sorted(action_inputs.items()):
        shape = tuple(value.shape) if hasattr(value, "shape") else "(n/a)"
        dtype = str(value.dtype) if hasattr(value, "dtype") else type(value).__name__
        print(f"  - {key}: shape={shape}, dtype={dtype}")

    # Show the true semantic hand-off tensors consumed by each subsystem.
    with torch.no_grad():
        print("System1 actual model-consumed inputs (EagleBackbone.forward):")
        for key in ("input_ids", "attention_mask", "pixel_values"):
            if key not in backbone_inputs:
                continue
            value = backbone_inputs[key]
            if isinstance(value, list):
                print(f"  - {key}: list(len={len(value)})")
                if len(value) > 0 and hasattr(value[0], "shape"):
                    print(f"    first[{0}]: shape={tuple(value[0].shape)}, dtype={value[0].dtype}")
            else:
                shape = tuple(value.shape) if hasattr(value, "shape") else "(n/a)"
                dtype = str(value.dtype) if hasattr(value, "dtype") else type(value).__name__
                print(f"  - {key}: shape={shape}, dtype={dtype}")

        backbone_output = policy.model.backbone(backbone_inputs)
        vl_embeds = backbone_output.backbone_features
        vl_attn_mask = backbone_output.backbone_attention_mask
        image_mask = backbone_output.image_mask
        valid_tokens = int(vl_attn_mask.sum().item())
        image_tokens = int((image_mask & vl_attn_mask).sum().item())
        text_tokens = valid_tokens - image_tokens

        print("System1 output -> System2 cross-attention context:")
        print(
            "  - backbone_features: "
            f"shape={tuple(vl_embeds.shape)}, dtype={vl_embeds.dtype}"
        )
        print(
            "  - backbone_attention_mask: "
            f"shape={tuple(vl_attn_mask.shape)}, dtype={vl_attn_mask.dtype}"
        )
        print(f"  - token counts: valid={valid_tokens}, image={image_tokens}, text_or_other={text_tokens}")

        action_head = policy.model.action_head
        features = action_head._encode_features(backbone_output, action_inputs)
        state_features = features.state_features
        batch_size = vl_embeds.shape[0]
        device = vl_embeds.device

        # In inference, diffusion starts from action noise; we use zeros here to dump assembly shapes only.
        action_seed = torch.zeros(
            size=(batch_size, action_head.config.action_horizon, action_head.action_dim),
            dtype=vl_embeds.dtype,
            device=device,
        )
        timestep0 = torch.zeros(size=(batch_size,), dtype=torch.long, device=device)
        action_tokens = action_head.action_encoder(action_seed, timestep0, action_inputs.embodiment_id)
        if action_head.config.add_pos_embed:
            pos_ids = torch.arange(action_tokens.shape[1], dtype=torch.long, device=device)
            pos_embs = action_head.position_embedding(pos_ids).unsqueeze(0)
            action_tokens = action_tokens + pos_embs
        sa_embs = torch.cat((state_features, action_tokens), dim=1)

        print("System2 diffusion model assembled inputs (DiT/AlternateVLDiT):")
        print(f"  - encoder_hidden_states (from system1): shape={tuple(vl_embeds.shape)}, dtype={vl_embeds.dtype}")
        print(f"  - hidden_states.state_tokens: shape={tuple(state_features.shape)}, dtype={state_features.dtype}")
        print(f"  - hidden_states.action_tokens: shape={tuple(action_tokens.shape)}, dtype={action_tokens.dtype}")
        print(f"  - hidden_states.concat(sa_embs): shape={tuple(sa_embs.shape)}, dtype={sa_embs.dtype}")
        print(f"  - timestep: shape={tuple(timestep0.shape)}, dtype={timestep0.dtype}")
        if action_head.config.use_alternate_vl_dit:
            print(f"  - image_mask: shape={tuple(image_mask.shape)}, dtype={image_mask.dtype}")
            print(
                "  - backbone_attention_mask: "
                f"shape={tuple(vl_attn_mask.shape)}, dtype={vl_attn_mask.dtype}"
            )


def main() -> None:
    args = _parse_args()

    try:
        embodiment = EmbodimentTag[args.embodiment_tag]
    except KeyError as exc:
        valid = ", ".join(e.name for e in EmbodimentTag)
        raise ValueError(f"Unknown embodiment tag '{args.embodiment_tag}'. Valid values: {valid}") from exc

    policy = Gr00tPolicy(
        embodiment_tag=embodiment,
        model_path=args.model_path,
        device=args.device,
        strict=args.strict,
    )

    modality_configs = policy.get_modality_config()
    loader = LeRobotEpisodeLoader(
        args.dataset_path,
        modality_configs=modality_configs,
        video_backend=args.video_backend,
    )

    traj = loader[args.traj_id]
    if args.step < 0 or args.step >= len(traj):
        raise IndexError(f"Step {args.step} out of range for trajectory {args.traj_id} (len={len(traj)})")

    step_data = extract_step_data(
        traj,
        args.step,
        modality_configs=modality_configs,
        embodiment_tag=embodiment,
        allow_padding=True,
    )
    if args.task_text:
        step_data.text = args.task_text

    language_key = modality_configs["language"].modality_keys[0]
    observation = _build_observation(step_data, language_key)
    video_paths = _resolve_video_paths(loader, modality_configs, args.traj_id)
    _print_input_dump(
        video_paths=video_paths,
        observation=observation,
        language_key=language_key,
        text_input=step_data.text,
    )
    if args.dump_tokenized or args.dump_system_inputs:
        _dump_tokenized_shapes(policy, observation)

    action, _ = policy.get_action(observation)

    print("=== GR00T Demo Result ===")
    print(f"Model: {args.model_path}")
    print(f"Dataset: {Path(args.dataset_path).as_posix()}")
    print(f"Embodiment: {embodiment.name} ({embodiment.value})")
    print(f"Trajectory: {args.traj_id}, step: {args.step}")
    print("Action keys and shapes:")
    for key, value in action.items():
        print(f"  - {key}: {value.shape}")

    # Print first action vector for each modality key
    print("\nFirst predicted action timestep (batch=0, t=0):")
    for key, value in action.items():
        print(f"  - {key}: {value[0, 0].tolist()}")

    if args.save_json:
        output = _jsonify_action(action)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
        print(f"\nSaved action JSON to: {args.save_json}")


if __name__ == "__main__":
    main()
