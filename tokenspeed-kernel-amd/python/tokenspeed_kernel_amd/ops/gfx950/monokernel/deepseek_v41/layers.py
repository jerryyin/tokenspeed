# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Which launches each DeepSeek V4.1 layer runs, and where they tag.

A target layer runs K1 (the attention seam and front, the compressor on a KV
owner, the KV insert), K2 (the attention back, the attention all-reduce, the
FFN seam, the MoE and the MoE all-reduce), and between them K2i on an index
source layer (the indexer's scores and top-k). :func:`layer_specs` reads each
layer's role from the checkpoint configuration and from the runtime's layer
mapping (``tokenspeed.runtime.layers.attention.deepseek_v41_geometry.
v41_layer_mapping``: the KV owner and index source of every layer, -1 for an
SWA-only layer), which the seam passes in, so this package never re-derives
it.

Launch tags: the framework tags a launch's mailbox pairs with
``plan.launch_tag(step, slot)``, ``slot < plan.LAYER_SLOTS`` (64). V4.1 runs up
to three launches a layer over 40 target layers, more than 64 slots, so each
launch kind gets its own disjoint area of the scratch buffer
(:func:`scratch_bases`) and the slot is the layer alone: two launches with the
same tag never share a pair. The DSpark draft runs its own forward with its own
step counter, so its layers reuse slots from 0 (:func:`launch_slot`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (
    LAYER_SLOTS,
    REGION_ALIGN_PAIRS,
)

K1, K2I, K2 = "k1", "k2i", "k2"
LAUNCH_KINDS = (K1, K2I, K2)


@dataclass(frozen=True)
class LayerSpec:
    """One decoder layer's role in the decode step.

    Args:
        index: Layer index (target 0..39; DSpark draft layers follow).
        ratio: KV compression ratio (0: SWA only).
        compressor: Owns compressed KV: its K1 runs the compressor and writes
            the compressed entry a step completes.
        index_source: Runs the indexer (K2i) and publishes the selection that
            later layers with the same source reuse.
        reindex: An index source whose KV owner is another layer: it scores
            the candidate blocks of the candidate source, not the full history.
        candidate_producer: Also selects the candidate blocks (layer 20).
        engram: The regular Engram runs before K1 (layers 1, 14).
        settled_input: K1 takes the residual with no pending post to fold
            (layer 0, after the embedding; an Engram layer, whose caller
            finishes the pending post before Engram, as TokenSpeed's
            ``_run_layer`` does).
        dspark_tap: The layer's input is captured for the DSpark draft
            (``dspark_target_layer_ids``).
        draft: A DSpark draft layer (window-only attention, its own MoE).
    """

    index: int
    ratio: int
    compressor: bool
    index_source: bool
    reindex: bool
    candidate_producer: bool
    engram: bool
    settled_input: bool
    dspark_tap: bool
    draft: bool = False

    @property
    def launches(self) -> tuple[str, ...]:
        return (K1, K2I, K2) if self.index_source else (K1, K2)

    @property
    def selected(self) -> bool:
        """The attention reads a selection of compressed rows besides its
        window."""
        return self.ratio > 0


def layer_specs(
    text_config: Mapping,
    kv_owners: Sequence[int],
    index_sources: Sequence[int],
) -> tuple[LayerSpec, ...]:
    """The target's layers from the checkpoint's ``text_config`` and the
    runtime's layer mapping (``v41_layer_mapping``)."""
    layers = int(text_config["num_hidden_layers"])
    ratios = [int(r) for r in text_config["compress_ratios"][:layers]]
    if len(kv_owners) != layers or len(index_sources) != layers:
        raise ValueError(f"a layer mapping of {layers} layers is needed")
    if layers > LAYER_SLOTS - 1:
        raise ValueError(f"{layers} layers exceed the {LAYER_SLOTS - 1} tag slots")
    candidate = int(text_config.get("candidate_source_layer_id", -1))
    engram = {int(i) for i in text_config.get("engram_layer_ids", ())}
    taps = {int(i) for i in text_config.get("dspark_target_layer_ids", ())}
    specs = []
    for i in range(layers):
        owner, source = int(kv_owners[i]), int(index_sources[i])
        swa = ratios[i] == 0
        if (owner < 0) != swa or (source < 0) != swa or owner > i or source > i:
            # An SWA-only layer has neither; a compressed one has both, at or
            # before it.
            raise ValueError(
                f"layer {i}: ratio {ratios[i]} with owner {owner}, source {source}"
            )
        specs.append(
            LayerSpec(
                index=i,
                ratio=ratios[i],
                compressor=owner == i,
                index_source=source == i,
                reindex=source == i and owner != i,
                candidate_producer=i == candidate,
                engram=i in engram,
                settled_input=i == 0 or i in engram,
                dspark_tap=i in taps,
            )
        )
    return tuple(specs)


def draft_layer_specs(text_config: Mapping) -> tuple[LayerSpec, ...]:
    """The DSpark draft's layers: window-only attention, no indexer; the
    first takes the draft's own settled input (its ``main_proj`` output)."""
    first = int(text_config["num_hidden_layers"])
    count = int(text_config.get("num_nextn_predict_layers", 0))
    ratios = [int(r) for r in text_config["compress_ratios"][first : first + count]]
    if any(ratios) or len(ratios) != count:
        raise ValueError(f"DSpark draft layers must be SWA only, got ratios {ratios}")
    return tuple(
        LayerSpec(
            index=first + j,
            ratio=0,
            compressor=False,
            index_source=False,
            reindex=False,
            candidate_producer=False,
            engram=False,
            settled_input=j == 0,
            dspark_tap=False,
            draft=True,
        )
        for j in range(count)
    )


def launch_slot(spec: LayerSpec, first_draft: int = 0) -> int:
    """The tag slot of every launch of ``spec`` (its kind picks its scratch
    area, :func:`scratch_bases`): the layer index, or for a draft layer its
    index within the draft (``spec.index - first_draft``), the draft's forward
    having a step counter of its own."""
    slot = spec.index - first_draft if spec.draft else spec.index
    if not 0 <= slot < LAYER_SLOTS - 1:
        raise ValueError(f"layer {spec.index} has no tag slot below {LAYER_SLOTS - 1}")
    return slot


def scratch_bases(pairs: Mapping[str, int]) -> dict[str, int]:
    """Pair offset of each launch kind's area in the shared scratch buffer,
    from each kind's largest ``Plan.scratch_pairs`` over the layers and row
    counts. Areas start on the plan's region alignment and never overlap."""
    bases, offset = {}, 0
    for kind in LAUNCH_KINDS:
        bases[kind] = offset
        offset += -(-int(pairs.get(kind, 0)) // REGION_ALIGN_PAIRS) * REGION_ALIGN_PAIRS
    bases["total"] = offset
    return bases


__all__ = [
    "K1",
    "K2",
    "K2I",
    "LAUNCH_KINDS",
    "LayerSpec",
    "draft_layer_specs",
    "launch_slot",
    "layer_specs",
    "scratch_bases",
]
