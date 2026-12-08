"""SmolVLA + RoboTTT: test-time-training memory inside SmolVLA's action expert.

Where the memory lives
----------------------
SmolVLA's action expert runs one transformer layer per VLM layer. Its MLPs are called on the action
tokens only (the VLM prefix goes through the VLM's own layers), *after* those tokens have attended
to the camera/language/state prefix. We hook ``lm_expert.layers[i].mlp`` for the configured layers:
RoboTTT's TTTWrapper adds ``memory(tokens) * tanh(layerscale)`` to the MLP output (layerscale starts
at ~1e-4, so at init the policy behaves exactly like the pretrained SmolVLA) and updates the fast
weights with one gradient step of its key->value binding loss per timestep (= per action chunk).

Timesteps
---------
A training sample is a sequence of ``2 * T`` timesteps: ``T`` chunks of a *context* episode followed by
``T`` chunks of a *target* episode with the same pick order. Each timestep is an ordinary SmolVLA
sample (observation at frame f, action chunk [f, f+50)). RoboTTT packs (batch, time) into the batch
dim for one big SmolVLA forward; the TTT hook unpacks time and runs the fast-weight recurrence over it,
so fast weights flow from the context chunks into the target chunks without a reset.

* Inner loop (TTT): every timestep, context and target, in training and at inference.
* Outer loop (flow-matching loss): target timesteps only (``loss_mask``); gradients still reach the
  context timesteps through the differentiable fast-weight updates.
* Context chunks are fed with their *clean* demonstration actions (flow time = ``context_time``,
  0 by default), identically in training and at inference, where the demo's recorded actions are
  available but never executed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import Tensor, nn

from robo_ttt import MemoryKeyValueBind, RoboTTT, TTTWrapper

TTT_CONFIG_NAME = "ttt_config.json"
TTT_WEIGHTS_NAME = "ttt_memory.pt"


@dataclass
class TTTConfig:
    # Indices of SmolVLA action-expert layers whose MLP output is augmented with TTT memory.
    layers: list[int] = field(default_factory=lambda: [8])
    # Hidden width of the 2-layer MLP memory, as a multiple of the expert width (720 for smolvla_base).
    memory_hidden_mult: float = 2.0
    learned_forget: bool = True
    muon_update: bool = False
    init_ttt_lr: float = 1e-2
    # Flow-matching time used for context (demonstration) chunks. SmolVLA convention: 0 = clean actions.
    context_time: float = 0.0
    # Timesteps per episode (T) and frames between consecutive timesteps. The stride must equal the
    # number of actions executed per chunk at inference so memory steps line up with replanning steps.
    steps_per_episode: int = 17
    stride: int = 50
    # Truncated BPTT through the fast weights (None = full backprop through the whole 2T sequence).
    tbptt_step_size: int | None = None

    def save(self, directory: Path) -> None:
        (Path(directory) / TTT_CONFIG_NAME).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, directory: Path) -> TTTConfig:
        return cls(**json.loads((Path(directory) / TTT_CONFIG_NAME).read_text()))


class Float32TTTWrapper(TTTWrapper):
    """TTTWrapper that runs in float32 whatever dtype the hooked SmolVLA layer uses (bf16 VLM / fp32 expert)."""

    def forward(self, action_chunks, prev_fast_weights=None, tbptt_step_size=None):
        dtype = action_chunks.dtype
        out, next_fast_weights, intermediates = super().forward(
            action_chunks.float(), prev_fast_weights=prev_fast_weights, tbptt_step_size=tbptt_step_size
        )
        return out.to(dtype), next_fast_weights, intermediates


class SmolVLAFlowCore(nn.Module):
    """Tensor-only facade over a SmolVLAPolicy so RoboTTT can pack (batch, time) into the batch dim.

    ``forward`` returns the per-sample flow-matching loss (shape ``(batch,)``) averaged over valid
    (non-padded) actions and real action dims, exactly as ``SmolVLAPolicy.forward(reduction="none")``.
    """

    def __init__(self, policy: nn.Module):
        super().__init__()
        self.policy = policy
        self.action_dim = policy.config.action_feature.shape[0]

    def forward(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
        state: Tensor,
        actions: Tensor,
        action_is_pad: Tensor,
        time: Tensor,
        noise: Tensor | None = None,
        return_unreduced_loss: bool = True,
    ) -> Tensor:
        losses = self.policy.model.forward(
            list(images), list(img_masks), lang_tokens, lang_masks, state, actions, noise, time
        )
        losses = losses[:, :, : self.action_dim]
        valid = (~action_is_pad.bool()).unsqueeze(-1)
        num_valid = (valid.sum(dim=(1, 2)) * self.action_dim).clamp_min(1)
        return (losses * valid).sum(dim=(1, 2)) / num_valid

    def sample(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
        state: Tensor,
        noise: Tensor | None = None,
    ) -> Tensor:
        actions = self.policy.model.sample_actions(
            list(images), list(img_masks), lang_tokens, lang_masks, state, noise=noise
        )
        return actions[:, :, : self.action_dim]


def expert_mlp_path(layer: int) -> str:
    return f"policy.model.vlm_with_expert.lm_expert.layers.{layer}.mlp"


def build_robo_ttt(policy: nn.Module, cfg: TTTConfig) -> RoboTTT:
    """Wrap a SmolVLAPolicy with RoboTTT memory on the configured action-expert layers."""
    core = SmolVLAFlowCore(policy)
    dim = policy.model.vlm_with_expert.expert_hidden_size
    num_layers = len(policy.model.vlm_with_expert.lm_expert.layers)
    for layer in cfg.layers:
        if not 0 <= layer < num_layers:
            raise ValueError(f"TTT layer {layer} out of range: the action expert has {num_layers} layers.")

    hidden = int(dim * cfg.memory_hidden_mult)
    memory = MemoryKeyValueBind(
        dim,
        nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)),
        learned_forget=cfg.learned_forget,
        muon_update=cfg.muon_update,
        init_lr=cfg.init_ttt_lr,
    )
    wrapper = Float32TTTWrapper(dim, memory=memory, tbptt_step_size=cfg.tbptt_step_size)

    model = RoboTTT(
        core,
        ttt_wrapper=wrapper,
        ttt_module_paths=tuple(expert_mlp_path(layer) for layer in cfg.layers),
        batch_time_arg="state",
        times_arg="time",
        unreduced_loss_arg="return_unreduced_loss",
    )
    device = next(policy.parameters()).device
    return model.to(device)


def save_ttt(model: RoboTTT, cfg: TTTConfig, directory: Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cfg.save(directory)
    torch.save(model.ttt_wrappers.state_dict(), directory / TTT_WEIGHTS_NAME)


def load_ttt(policy: nn.Module, directory: Path) -> tuple[RoboTTT, TTTConfig]:
    cfg = TTTConfig.load(directory)
    model = build_robo_ttt(policy, cfg)
    state = torch.load(Path(directory) / TTT_WEIGHTS_NAME, map_location=next(policy.parameters()).device)
    model.ttt_wrappers.load_state_dict(state)
    return model, cfg
