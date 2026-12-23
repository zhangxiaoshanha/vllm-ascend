# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transport layout for Flash L19 continuations. No platform or connector imports."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from time import monotonic_ns
from typing import Any

import numpy as np
import torch
from vllm.logger import logger

from vllm_ascend import envs

WINDOW = 128
CUT = 20
C2_SOURCES = (2, 8, 14)
TAG_BYTES = 16
PROTOCOL = 2
ALIGNMENT = 2 * 1024 * 1024


def handoff_trace_enabled() -> bool:
    mode = envs.VLLM_ASCEND_HANDOFF_TRACE
    return mode == "1" or (os.path.isabs(mode) and os.path.isfile(mode))


def trace_handoff(stage: str, key: str, **fields) -> None:
    """Follow a local marker at event boundaries, including after repeated toggles."""
    if not handoff_trace_enabled():
        return
    # D uses the original P ID. Keep request text, raw IDs and tickets out of logs.
    ref = hashlib.sha256(key.encode()).hexdigest()[:24]
    if stage in ("P.admit", "P.wait", "P.issue", "P.release", "D.reserve", "D.ready", "D.retire", "D.resumed"):
        fields["mono_ns"] = monotonic_ns()
    logger.info("P8TRACE %s", json.dumps(dict(ref=ref, stage=stage, **fields), separators=(",", ":")))


def replay_rows(length: int, block: int) -> int:
    # Global KV ends at the last complete page. L20 also needs its replay
    # window, even when later decoder layers can trim down to WINDOW rows.
    return WINDOW + length % block


@dataclass(frozen=True)
class Ticket:
    slot: int
    generation: str
    length: int

    def for_request(self, engine_id: str, request_id: str) -> Ticket:
        # Bind the on-device markers to the producer identity too. The nonce
        # travels via the scheduler, the bound tag via the registered slot.
        data = json.dumps([self.slot, self.generation, self.length, engine_id, request_id]).encode()
        return Ticket(self.slot, hashlib.blake2b(data, digest_size=TAG_BYTES).hexdigest(), self.length)

    def encode(self, params: dict, tokens) -> list[int | str]:
        # Detect accidental cross-wiring by a proxy, including equal-length
        # prompts. This is a consistency check inside a trusted deployment.
        header = [PROTOCOL, self.slot, self.generation, self.length]
        identity = [
            params["remote_engine_id"],
            params["remote_request_id"],
            params["remote_num_cached_tokens"],
            params["remote_block_ids"],
        ]
        digest = hashlib.blake2b(json.dumps([header, identity]).encode(), digest_size=TAG_BYTES)
        digest.update(np.asarray(tokens, dtype="<i4"))
        return [*header, digest.hexdigest()]

    @staticmethod
    def parse(params: dict, tokens) -> Ticket | None:
        value = params.get("encoder_ticket")
        if not isinstance(value, (tuple, list)) or len(value) != 5 or tokens is None:
            return None
        version, slot, generation, size, checksum = value
        if (
            type(version) is not int
            or version != PROTOCOL
            or type(slot) is not int
            or slot < 0
            or type(size) is not int
            or size != len(tokens)
            or size <= 2 * WINDOW
            or not isinstance(generation, str)
            or len(generation) != TAG_BYTES * 2
            or any(c not in "0123456789abcdef" for c in generation)
            or not int(generation, 16)
        ):
            return None
        ticket = Ticket(slot, generation, size)
        try:
            if isinstance(checksum, str) and checksum == ticket.encode(params, tokens)[-1]:
                return ticket
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        return None


@dataclass(frozen=True)
class Plane:
    group: int
    cache: torch.Tensor
    name: str
    # Rows per logical token group. Zero indicates a circular C2 residual.
    ratio: int


class EncoderPool:
    """One registered region per worker. The wire format never contains local block IDs."""

    def __init__(self, count: int, block: int, device: torch.device):
        self.count = count
        self.block = block
        self.planes: list[Plane] = []
        self.views: dict[str, torch.Tensor] = {}
        self.progress: dict[int, tuple[str, int]] = {}
        self.available = list(range(count))
        self.pending: dict[str, Any] = {}
        self.ready: dict[str, tuple[int, int]] = {}
        self.cancelled: set[str] = set()
        self.remote_ids: dict[int, str] = {}
        self.stats: Counter[str] = Counter()
        self.retired: dict[int, Any] = {}
        self.stride, slices = self._layout(block)
        alignment = ALIGNMENT if device.type != "cpu" else 1
        backing = torch.zeros(count * self.stride + alignment - 1, dtype=torch.uint8, device=device)
        start = -backing.data_ptr() % alignment
        self.storage = backing[start : start + count * self.stride].view(count, self.stride)
        for name, (start, end, shape, dtype) in slices.items():
            self.views[name] = self.storage[:, start:end].view(dtype).view(count, *shape)
        self.states_offset = slices["states"][0]

    @staticmethod
    def _layout(block: int):
        # Keep the large state array last. READ stops just after the final
        # used row and its tag, even though slots have a fixed maximum size.
        capacity = WINDOW + block - 1
        sizes = [
            ("tag", (TAG_BYTES,), torch.uint8),
            ("swa", (CUT, WINDOW, 1, 512), torch.bfloat16),
            ("ring", (3, 1, 1, 1024), torch.float32),
            ("main", (3, block // 2, 1, 512), torch.bfloat16),
            ("index", (3, block // 2, 1, 128), torch.int8),
            ("scale", (3, block // 2, 1, 1), torch.float16),
            ("mix", (capacity, 4), torch.float32),
            ("states", (capacity, 4, 5120), torch.bfloat16),
        ]
        offset = 0
        slices = {}
        for name, shape, dtype in sizes:
            nbytes = torch.Size(shape).numel() * dtype.itemsize
            slices[name] = (offset, offset + nbytes, shape, dtype)
            offset += nbytes
        return (offset + TAG_BYTES + 511) // 512 * 512, slices

    @classmethod
    def reserved_bytes(cls, count: int, block: int) -> int:
        return cls._layout(block)[0] * count + ALIGNMENT - 1 if count else 0

    def wire_bytes(self, length: int) -> int:
        states = self.views["states"]
        return (
            self.states_offset + replay_rows(length, self.block) * states.stride(1) * states.element_size() + TAG_BYTES
        )

    def end_tag(self, slot: int, length: int) -> torch.Tensor:
        end = self.wire_bytes(length)
        return self.storage[slot, end - TAG_BYTES : end]

    @property
    def region(self) -> tuple[int, int, int]:
        return self.storage.data_ptr(), self.stride, self.count

    def reserve(self, key, req) -> None:
        self.stats["tickets"] += 1
        # Slot ownership changes on the runner thread only. The transfer
        # executor just fills the reserved bytes and sets encoder_received.
        for slot, event in list(self.retired.items()):
            if event.query():
                self.available.append(slot)
                del self.retired[slot]
        if key in self.pending or key in self.ready:
            self.stats["duplicate"] += 1
            self.cancel(key)
            return
        if self.available:
            req.encoder_target = self.available.pop()
            self.pending[key] = req
        else:
            self.stats["capacity"] += 1

    def snapshot(self):
        # Keep request outcomes separate from chunk counts. Some tickets
        # can still be waiting for a READ or another replay step.
        counts = dict(self.stats)
        tickets, ready = self.stats["tickets"], self.stats["ready"]
        percentages = {
            key: round(100 * self.stats[key] / ready, 2) if ready else None
            for key in (
                "resumed",
                "draft_layout",
                "floor",
                "stale",
                "overrun",
                "invalid_destination",
                "prompt_scores",
                "full",
                "cancelled",
                "split_aborted",
            )
            if key == "resumed" or self.stats[key]
        }
        return {
            **counts,
            "pct_of_ready": percentages,
            "resumed_pct_of_tickets": round(100 * self.stats["resumed"] / tickets, 2) if tickets else None,
        }

    def complete(self, key: str, failed: bool) -> None:
        req = self.pending.pop(key, None)
        if req is None:
            return
        if failed or key in self.cancelled or not req.encoder_received:
            self.stats[
                "kv_error" if failed else "cancelled_before_ready" if key in self.cancelled else "read_miss"
            ] += 1
            self.available.append(req.encoder_target)
        else:
            self.stats["ready"] += 1
            self.remote_ids[req.encoder_target] = req.remote_request_id
            self.ready[key] = req.encoder_target, req.local_num_prompt_tokens
        trace_handoff(
            "D.ready",
            req.remote_request_id,
            published=key in self.ready,
            failed=bool(failed),
            cancelled=key in self.cancelled,
        )
        self.cancelled.discard(key)

    def cancel(self, key: str, reason: str = "cancelled") -> None:
        if key in self.pending:
            self.cancelled.add(key)
        elif key in self.ready:
            slot = self.ready.pop(key)[0]
            trace_handoff("D.fallback", self.remote_ids.get(slot, key), reason=reason)
            self.stats[reason] += 1
            self.remote_ids.pop(slot, None)
            self.available.append(slot)

    def retire(self, slots: list[int]) -> None:
        # An asynchronous runner can enqueue the next READ before the L20
        # gather on this stream completes. Never recycle a live destination.
        for slot in slots:
            if slot in self.remote_ids:
                trace_handoff("D.retire", self.remote_ids[slot], slot=slot, deferred=self.storage.device.type != "cpu")
            self.remote_ids.pop(slot, None)
        if self.storage.device.type == "cpu":
            self.available.extend(slots)
        elif slots:
            event = torch.npu.Event()
            event.record(torch.npu.current_stream(self.storage.device))
            self.retired.update(dict.fromkeys(slots, event))

    def capture_batch(self, exports, batch, tables, states, mix) -> None:
        for row, key in enumerate(batch.req_ids[: batch.num_reqs]):
            if key in exports:
                begin, end = batch.query_start_loc_np[row : row + 2]
                ticket = Ticket(*exports[key])
                start = int(batch.num_computed_prefill_tokens_np[row])
                self.capture(
                    ticket,
                    start,
                    states[begin:end],
                    mix[begin:end],
                    tables,
                    row,
                )
                if start + end - begin == ticket.length:
                    trace_handoff("P.capture", key, length=ticket.length)

    def bind(self, groups, caches) -> None:
        # Cache pages can alias other groups at different block IDs. Copy just the selected tensors.
        self.planes.clear()
        for layer in range(CUT):
            fields = [("swa_cache", "swa", 1)]
            if layer in C2_SOURCES:
                fields.extend(
                    [
                        ("compressor.state_cache", "ring", 0),
                        ("long_kv_cache", "main", 2),
                        ("indexer.k_cache", "index", 2),
                        ("indexer.k_cache", "scale", 2),
                    ]
                )
            for suffix, field, ratio in fields:
                key = f".layers.{layer}.self_attn.{suffix}"
                matches = [
                    (i, name)
                    for i, group in enumerate(groups)
                    for name in group.layer_names
                    if name.endswith(key) and ".mtp." not in name
                ]
                if len(matches) != 1:
                    raise ValueError(f"Missing or ambiguous encoder cache {key}")
                group_id, name = matches[0]
                tensor = caches[name]
                if isinstance(tensor, (tuple, list)):
                    tensor = tensor[int(field == "scale")]
                expected = self.views[field]
                rows = self.block // ratio if ratio else 32
                if tensor.dtype != expected.dtype or tuple(tensor.shape[1:]) != (rows, *expected.shape[-2:]):
                    raise ValueError(f"Unexpected {field} cache layout for {name}: {tensor.shape}, {tensor.dtype}")
                self.planes.append(Plane(group_id, tensor, field, ratio))

    def _active_planes(self, length):
        offsets = {}
        for plane in self.planes:
            ratio = plane.ratio
            if ratio == 0 and length % 2 == 0:
                continue
            if ratio == 2 and length % self.block < 2:
                continue
            index = offsets.get(plane.name, 0)
            offsets[plane.name] = index + 1
            yield plane, index

    def plan_restore(self, slot: int, length: int, block_ids, *, through: int | None = None):
        """Validate every destination before writing any plane.

        MRV2 sends the full CPU block list on admission and on resume. Use
        those exact page IDs for D to avoid a device-to-host synchronization.
        """
        copies = []
        for plane, index in self._active_planes(length):
            if block_ids is None or plane.group >= len(block_ids):
                return None
            pages = block_ids[plane.group]
            ratio = plane.ratio
            if ratio == 0:
                # The C2 ring has exactly one page per request.
                page, row, count = 0, (length - 1) % 32, 1
            else:
                tokens = WINDOW if ratio == 1 else length % self.block
                page, offset = divmod(length - tokens, self.block)
                row, count = offset // ratio, tokens // ratio
            source = self.views[plane.name][slot, index]
            # Merge only physically consecutive SWA pages. Never flatten a
            # strided cache into a temporary or write before full validation.
            if ratio == 1 and through is None and plane.cache.is_contiguous():
                span = (row + count + self.block - 1) // self.block
                if span > 1 and page + span <= len(pages):
                    first = int(pages[page])
                    if (
                        first > 0
                        and first + span <= plane.cache.shape[0]
                        and all(int(pages[page + j]) == first + j for j in range(1, span))
                    ):
                        dst = plane.cache[first : first + span].flatten(0, 1)
                        copies.append((dst[row : row + count], source[:count]))
                        continue
            start = 0
            seen = set()
            while start < count:
                if page >= len(pages):
                    # An initial chunk can stop before the unaligned final
                    # page has been allocated. This dry run never writes KV.
                    if (
                        through is not None
                        and ratio
                        and page == len(pages) == length // self.block
                        and page * self.block >= through
                    ):
                        break
                    return None
                block_id = int(pages[page])
                if not 0 < block_id < plane.cache.shape[0] or block_id in seen:
                    return None
                seen.add(block_id)
                size = min(count - start, plane.cache.shape[1] - row)
                copies.append((plane.cache[block_id, row : row + size], source[start : start + size]))
                start += size
                page += 1
                row = 0
        return copies

    def copy_window(self, slot: int, length: int, tables, request: int, *, restore: bool):
        if restore:
            # Standalone callers supply the original page tables. The runner
            # builds its plan before coordinating lengths across replicas.
            copies = self.plan_restore(slot, length, [table[request] for table in tables])
            if copies is None:
                return False
            for dst, src in copies:
                dst.copy_(src)
            return True

        # P may have accumulated blocks over many chunks. Validate its live
        # tables on device and suppress publication if a required page is null.
        addresses = {}
        validity = []
        for plane, index in self._active_planes(length):
            ratio = plane.ratio
            key = (plane.group, ratio, plane.cache.shape[0])
            if key not in addresses:
                if plane.group >= len(tables) or request >= tables[plane.group].shape[0]:
                    return self.storage.new_zeros((), dtype=torch.bool)
                table = tables[plane.group][request]
                required = 1 if not ratio else (length - 1) // self.block + 1
                if table.numel() < required:
                    return self.storage.new_zeros((), dtype=torch.bool)
                if not ratio:
                    blocks = table[:1].long()
                    rows = torch.full_like(blocks, (length - 1) % 32)
                else:
                    start = length - WINDOW if ratio == 1 else length - length % self.block
                    positions = torch.arange(start // ratio, length // ratio, device=table.device)
                    size = self.block // ratio
                    blocks = table.index_select(0, positions // size).long()
                    rows = positions % size
                validity.append(((blocks > 0) & (blocks < plane.cache.shape[0])).all())
                addresses[key] = blocks.clamp(0, plane.cache.shape[0] - 1), rows
            blocks, rows = addresses[key]
            target = self.views[plane.name][slot, index, : rows.numel()]
            target.copy_(plane.cache[blocks, rows])
        return torch.stack(validity).all() if validity else None

    def capture(self, ticket: Ticket, start: int, states: torch.Tensor, mix: torch.Tensor, tables, request: int):
        """Append the chunk's overlap with the complete replay interval in prompt order."""
        slot, generation, length = ticket.slot, ticket.generation, ticket.length
        floor = length - replay_rows(length, self.block)
        end = start + states.shape[0]
        if end <= floor:
            return
        first = max(start, floor)
        if first == floor:
            # Chunks overwrite every transmitted state row before the tags
            # become valid. Only the fixed region has unused padding/planes.
            self.storage[slot, : self.states_offset].zero_()
            self.progress[slot] = generation, floor
        if self.progress.get(slot) != (generation, first) or end > length:
            self.progress.pop(slot, None)
            self.views["tag"][slot].zero_()
            return
        dest = slice(first - floor, end - floor)
        self.views["states"][slot, dest].copy_(states[first - start :])
        self.views["mix"][slot, dest].copy_(mix[first - start :])
        self.progress[slot] = generation, end
        if end == length:
            valid = self.copy_window(slot, length, tables, request, restore=False)
            # Publication follows all payload copies on the model stream. The cache-only
            # output event orders publication before the scheduler can expose the ticket.
            tag = torch.tensor(list(bytes.fromhex(generation)), dtype=torch.uint8, device="cpu")
            tag = tag.to(self.storage.device, non_blocking=True)
            if valid is not None:
                tag = torch.where(valid, tag, 0)
            self.views["tag"][slot].copy_(tag)
            self.end_tag(slot, length).copy_(tag)
            self.progress.pop(slot, None)

    def valid(self, slot: int, ticket: Ticket) -> bool:
        # Called only on the transfer executor, never on the scheduler or model stream.
        tags = torch.stack([self.views["tag"][slot], self.end_tag(slot, ticket.length)])
        return bytes(tags.cpu().flatten().tolist()) == bytes.fromhex(ticket.generation) * 2
