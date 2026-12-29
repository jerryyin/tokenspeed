# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Protocol adapted from AITER mega_moe_small_m.py (ROCm/aiter#7788).
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Adapted for Gluon and Petit's peer heap by TokenSpeed. See THIRDPARTYNOTICES.
"""EXPERIMENT. Persistent EP8 decode with queues of expert-contiguous pairs.

Scheduling design from amd-kernels fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8
(Apache-2.0, amd-kernels contributors and Advanced Micro Devices, Inc.).
Implemented with Petit's direct push, MXFP4 tiles and BF16 return protocol.
"""

from lib.gemm.rocm.intrinsics import (
    BufferResource,
    amdgcn_readfirstlane,
    lds_load,
    lds_store_masked,
)
from lib.moe.rocm.comm.barrier import system_fence_acquire
from lib.moe.rocm.mega_moe.mega_moe_two_stage_kernel import (
    MegaMoETwoStageCommComputeKernel,
)
from lib.moe.rocm.mega_moe.scheduler import Work
from lib.tal.device import device_method
from lib.tal.tensor_ops import load_words
from tokenspeed_kernel._triton import gl as l


class JointDecode(MegaMoETwoStageCommComputeKernel):
    # Unused word after the fused prompt counters in the private grid-sync line.
    kEntry = 96

    def __init__(self, config, input_bf16):
        super().__init__(
            config,
            True,
            kInputBf16=input_bf16,
            kFuseStage2=True,
            kShareW2=True,
            kPipelinedDispatch=True,
            kDecodeCombine=config.kNumSMs,
        )
        self.kJointDecode = True
        self.kQuantRouteStride = self.kThreads // 32
        self.kQuantize = input_bf16
        assert self.Workspace.kMaxGridSyncSlots * 4 <= self.kEntry
        assert self.kEntry + 4 <= self.Workspace.kCacheLineBytes
        assert self.kNumSMs == 256 and self.kNumWarps == 8
        assert self.Scheduler.kNumExpertsPerRank == 52
        assert self.kStage1TileCount == 9 and self.kStage2BlockRows == 32

    @device_method
    def DispatchJoint(self, state, ws, shm, tid, wid, wtid):
        # Assign the owner to the first resident worker. The entry ticket
        # wraps on a grid boundary. Every call still advances all 256 epochs.
        ordinal = self.ReadyIncrement(ws, shm, tid, self.kEntry, 1) % self.kNumSMs
        state, epoch = self.TokenDispatch.Dispatch(
            state, ordinal, tid, wid, wtid, plan_only=True, dynamic_producers=True
        )
        self.TokenDispatch.WaitForLocalPlan(state, epoch, tid)
        system_fence_acquire()
        # BuildDestinationPlan cleared both sets of eight heads. Drain each
        # producer queue before any wait that depends on unclaimed work.
        if self.kQuantize:
            head = self.Workspace.DirectPushWorkHeadOffset(1, 1)
            slot = self.ReadyIncrement(ws, shm, tid, head, 1)
            while slot < self.TokenDispatch.kProducerBlocks:
                self.TokenDispatch.QuantizeLocalRows(state, slot, tid)
                slot = self.ReadyIncrement(ws, shm, tid, head, 1)
        push_head = self.Workspace.DirectPushWorkHeadOffset(2, 1)
        sender = self.ReadyIncrement(ws, shm, tid, push_head, 1)
        while sender < self.TokenDispatch.kProducerBlocks:
            self.TokenDispatch.PushPayload(
                state,
                sender,
                tid,
                wid,
                wtid,
                epoch & 1,
                self.TokenDispatch.Expected(epoch),
                self.TokenDispatch.kProducerBlocks,
            )
            sender = self.ReadyIncrement(ws, shm, tid, push_head, 1)
        return state, epoch, ordinal

    @device_method
    def Longest(self, ws, shm, tid, blocks, multi):
        # Only wave zero elects. Every wave must follow the very same
        # snapshot even as other workers race to claim the selected queue.
        lane = l.arange(
            0, 64, layout=l.BlockedLayout([1], [64], [l.num_warps()], [0])
        ).to(l.uint32)
        die = lane % 8
        heads = load_words(
            ws.local_,
            self.Workspace.DirectPushWorkHeadOffset(die),
            0,
            1,
            BufferResource.kSC0Bit | BufferResource.kSC1Bit,
            lane < 8,
        ).to(l.uint32)
        length = self.Scheduler.JointLength(blocks, die, multi)
        best = l.max(
            l.where((lane < 8) & (heads < length), (length - heads) * 8 + die, 0), 0
        )
        word = self.WorkId(shm)
        lds_store_masked(word + tid, best, tid == 0)
        l.barrier()
        value = lds_load(word).to(l.uint32)
        l.barrier()
        return value

    @device_method
    def Claim(self, ws, shm, tid, home, blocks, multi, end):
        die = home
        slot = self.ReadyIncrement(
            ws, shm, tid, self.Workspace.DirectPushWorkHeadOffset(die), 1
        )
        # Retry a lost steal. The common tail is safe only after the
        # independent prefix has been claimed in full on every die.
        exhausted = slot >= self.Scheduler.JointLength(blocks, die, multi)
        empty = l.full((), False, l.int1)
        while exhausted and not empty:
            best = self.Longest(ws, shm, tid, blocks, multi)
            empty = best == 0
            if not empty:
                die = best % 8
                slot = self.ReadyIncrement(
                    ws, shm, tid, self.Workspace.DirectPushWorkHeadOffset(die), 1
                )
                exhausted = slot >= self.Scheduler.JointLength(blocks, die, multi)
        if empty:
            if multi:
                return end
            tail = self.ReadyIncrement(
                ws, shm, tid, self.Workspace.DirectPushWorkHeadOffset(0, 1), 1
            )
            return l.minimum(blocks * self.kStage1TileCount, self.kNumSMs) + tail
        return self.Scheduler.JointIndex(blocks, die, slot, multi)

    @device_method
    def RunStage12CombineKernel(
        self,
        w13,
        scales_w13,
        num_tokens,
        padded_tokens,
        w13_bias,
        w2,
        scales_w2,
        w2_bias,
        base,
        rank,
        input_tokens,
        input_topk_ids,
        input_topk_weights,
        out,
        output_row_stride,
        shm,
        sm_id,
        tid,
    ):
        wid, wtid = tid // 64, tid % 64
        ws = self.Workspace.Initialize(base, rank)
        state = self.TokenDispatch.Construct(
            num_tokens, ws, shm, input_tokens, input_topk_ids, input_topk_weights
        )
        state, epoch, ordinal = self.DispatchJoint(state, ws, shm, tid, wid, wtid)
        plan = self.Scheduler.FetchRecvSumPerExpert(self.Scheduler.Construct(ws), wtid)
        blocks, multi = self.Scheduler.JointBlocks(plan)
        home = (
            l.inline_asm_elementwise(
                "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID, 0, 4)",
                "=s,s",
                [sm_id],
                l.uint32,
                is_pure=False,
                pack=1,
            )
            & 7
        )
        end = blocks * (self.kStage1TileCount + self.Scheduler.kLinear2Tiles // 2)
        done = l.full((), 0, l.uint32)
        active = l.full((), True, l.int1)
        while active:
            index = self.Claim(ws, shm, tid, home, blocks, multi, end)
            active = index < end
            if active:
                work = self.Scheduler.JointWork(plan, wtid, index, blocks)
                work = Work(
                    amdgcn_readfirstlane(work.phase),
                    amdgcn_readfirstlane(work.expert_idx),
                    amdgcn_readfirstlane(work.pool_block),
                    amdgcn_readfirstlane(work.pool_row),
                    amdgcn_readfirstlane(work.work_m),
                    amdgcn_readfirstlane(work.tile),
                )
                if work.phase == 0:
                    # Keep the scale repack indices local to the W13 branch.
                    lane_id = l.inline_asm_elementwise(
                        "", "=v,0", [tid], l.uint32, is_pure=False, pack=1
                    )
                    self.RunStage1(
                        ws,
                        shm,
                        state,
                        epoch,
                        w13,
                        scales_w13,
                        w13_bias,
                        work,
                        lane_id,
                        lane_id // 64,
                        lane_id % 64,
                    )
                else:
                    self.RunStage2FusedTicket(
                        ws, shm, w2, scales_w2, w2_bias, work, tid, wid, wtid
                    )
                    done += 1
                l.barrier()
        self.DecodeCombine.Finish(
            ws,
            plan,
            self.WorkId(shm),
            out,
            num_tokens,
            padded_tokens,
            output_row_stride,
            epoch,
            done,
            ordinal,
            tid,
            wid,
            wtid,
        )
