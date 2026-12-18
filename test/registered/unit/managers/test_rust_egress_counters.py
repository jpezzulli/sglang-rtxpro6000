"""CPU tests for the cached / reasoning counters on the Rust egress wire.

`push_generation` encodes the batch header as a POSITIONAL msgpack array, so the
column order is an ABI shared with `BatchHeader` in
`rust/sglang-server/src/message/response.rs`. These tests pin it from the producer
side, including the exact bytes of one frame — the same hex literal the Rust
decoder test reads, so the two halves cannot drift apart quietly.
"""

import struct
import unittest
from types import SimpleNamespace

import msgspec

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.rust_server import RustServer
from sglang.srt.managers.scheduler_components.output_streamer import (
    _GenerationStreamAccumulator,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

# Header positions, as `BatchHeader` declares them (12 extras columns hold their
# slots even when nothing asked for them, so the counters are always last).
CACHED_COL, REASONING_COL, HEADER_WIDTH = 16, 17, 18

# The frame `test_frame_bytes_match_the_header_the_rust_decoder_reads` produces,
# hex-encoded: it is the input of `decodes_the_header_python_actually_produces` in
# `message/response.rs`. Regenerate with `python -m
# test.registered.unit.managers.test_rust_egress_counters` after a deliberate
# column change and update both sides together.
PINNED_FRAME_HEX = (
    "dc001293a57269642d30a472696431a47269643293c0c0c09303030393010201"
    "9090909090909090909090909307000493000506"
)


class _FakeReq:
    """The scheduler state `accept` reads, with the counters under test."""

    def __init__(self, rid, output_ids, *, cached_tokens=0, reasoning_tokens=0):
        self.rid = rid
        self.http_worker_ipc = None
        self.finished_reason = None
        self.finished_output = False
        self.finished_len = None
        self.stream = True
        self.sampling_params = SimpleNamespace(
            stream_interval=1,
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
            no_stop_trim=False,
        )
        self.output_ids = output_ids
        self.output_ids_through_stop = output_ids
        self.send_token_offset = 0
        self.send_output_token_logprobs_offset = 0
        self.send_decode_id_offset = 0
        self.decoded_text = ""
        self.origin_input_ids = [1, 2, 3]
        self.cached_tokens = cached_tokens
        self.reasoning_tokens = reasoning_tokens
        self.retraction_count = 0
        self.time_stats = None
        self.return_hidden_states = False
        self.return_routed_experts = False
        self.return_indexer_topk = False
        self.return_sampling_mask = False
        self.input_logprob_sent = False
        self.logprob = SimpleNamespace()
        self.mm_image_tokens = 0
        self.mm_audio_tokens = 0
        self.mm_video_tokens = 0
        self.multimodal_inputs = None
        self.customized_info = None
        self.weight_version_events = []

    def finished(self):
        return False

    def check_match_stop_str_prefix(self):
        return False

    def init_incremental_detokenize(self):
        return self.output_ids_through_stop, 0


def _accumulator(rust_server_mode):
    return _GenerationStreamAccumulator(
        return_logprob=False,
        return_hidden_states=False,
        return_routed_experts=False,
        return_indexer_topk=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        disaggregation_mode=DisaggregationMode.NULL,
        default_stream_interval=1,
        default_force_stream_interval=1,
        get_cached_tokens_details=lambda req: None,
        current_weight_version="default",
        rust_server_mode=rust_server_mode,
    )


class _CapturingServer:
    """Stands in for the extension module: keeps the last egress frame."""

    def __init__(self):
        self.frames = []

    def push_decode_result_batch(self, header, data_cols):
        self.frames.append((header, [bytes(col) for col in data_cols]))
        return True

    def header(self, index=0):
        return msgspec.msgpack.decode(self.frames[index][0])


class TestRustEgressCounters(unittest.TestCase):
    def setUp(self):
        self.server = _CapturingServer()
        self.rust = RustServer(server=self.server, mm_spec=None)

    def _push(self, reqs):
        accumulator = _accumulator(rust_server_mode=True)
        for req in reqs:
            accumulator.accept(req=req)
        payload = accumulator.to_payload(dp_rank=0, is_idle_batch=False)
        self.rust.push_generation(payload)
        return self.server.header()

    def test_rust_mode_carries_both_counters_per_request(self):
        header = self._push(
            [
                _FakeReq("rid0", [10], cached_tokens=7, reasoning_tokens=0),
                _FakeReq("rid1", [11, 12], cached_tokens=0, reasoning_tokens=5),
                _FakeReq("rid2", [13], cached_tokens=4, reasoning_tokens=6),
            ]
        )
        self.assertEqual(len(header), HEADER_WIDTH)
        self.assertEqual(header[0], ["rid0", "rid1", "rid2"])
        self.assertEqual(header[2], [3, 3, 3], "prompt tokens, per request")
        self.assertEqual(header[3], [1, 2, 1], "token deltas, per request")
        # Distinct per request and NOT in any sorted order, so a reader that read
        # one column for the whole batch, or indexed a column by chunk instead of
        # by request, cannot pass.
        self.assertEqual(header[CACHED_COL], [7, 0, 4])
        self.assertEqual(header[REASONING_COL], [0, 5, 6])

    def test_an_all_zero_batch_ships_empty_counter_columns(self):
        header = self._push(
            [_FakeReq("rid0", [10], cached_tokens=0, reasoning_tokens=9)]
        )
        # The Rust decoder reads an absent entry as 0, so an empty column is the
        # same statement as an all-zero one — and much smaller at B=4096.
        self.assertEqual(header[CACHED_COL], [])
        self.assertEqual(header[REASONING_COL], [9])

    def test_the_counters_hold_their_own_positions_alongside_logprobs(self):
        """A frame that DOES carry logprobs must keep the counters last, or the
        positional decode pairs a request's cache hit with a token logprob."""
        accumulator = _accumulator(rust_server_mode=True)
        req = _FakeReq("rid0", [10], cached_tokens=9, reasoning_tokens=2)
        accumulator.output_token_logprobs_val = [[-0.5]]
        accumulator.output_token_logprobs_idx = [[10]]
        accumulator.input_token_logprobs_val = [[]]
        accumulator.input_token_logprobs_idx = [[]]
        accumulator.output_top_logprobs_val = [[]]
        accumulator.output_top_logprobs_idx = [[]]
        accumulator.input_top_logprobs_val = [[]]
        accumulator.input_top_logprobs_idx = [[]]
        accumulator.output_token_ids_logprobs_val = [[]]
        accumulator.output_token_ids_logprobs_idx = [[]]
        accumulator.input_token_ids_logprobs_val = [[]]
        accumulator.input_token_ids_logprobs_idx = [[]]
        accumulator.accept(req=req)
        accumulator.has_input_top_logprobs_flat = False
        payload = accumulator.to_payload(dp_rank=0, is_idle_batch=False)
        self.rust.push_generation(payload)

        header = self.server.header()
        self.assertEqual(len(header), HEADER_WIDTH)
        self.assertEqual(header[4], [1], "out_lp_lens: one output logprob")
        self.assertEqual(header[CACHED_COL], [9])
        self.assertEqual(header[REASONING_COL], [2])
        # The logprobs rode the raw buffer (one f32 + one i32), and every inactive
        # family added an empty column that concatenates to nothing.
        _, data_cols = self.server.frames[0]
        self.assertEqual(
            b"".join(data_cols),
            struct.pack("<ifi", 10, -0.5, 10),
            "output ids, then the logprob pair: one value, one token id",
        )

    def test_an_ordinary_python_payload_is_unchanged(self):
        """The Python detokenizer path ships exactly what it shipped before."""
        accumulator = _accumulator(rust_server_mode=False)
        req = _FakeReq("rid0", [10, 11], cached_tokens=7, reasoning_tokens=3)
        accumulator.accept(req=req)
        payload = accumulator.to_payload(dp_rank=0, is_idle_batch=False)

        self.assertEqual(payload.cached_tokens, [7])
        self.assertEqual(payload.reasoning_tokens, [3])
        self.assertEqual(payload.completion_tokens, [2])
        self.assertEqual(payload.cached_tokens_details, [None])
        self.assertEqual(payload.decoded_texts, [""])
        self.assertEqual(payload.read_offsets, [0])
        self.assertEqual(payload.http_worker_ipcs, [None])
        self.assertEqual(payload.output_ids, [[10, 11]])
        self.assertEqual(payload.decode_ids, [[10, 11]])

    def test_frame_bytes_match_the_header_the_rust_decoder_reads(self):
        self._push(
            [
                _FakeReq("rid-0", [10], cached_tokens=7, reasoning_tokens=0),
                _FakeReq("rid1", [11, 12], cached_tokens=0, reasoning_tokens=5),
                _FakeReq("rid2", [13], cached_tokens=4, reasoning_tokens=6),
            ]
        )
        frame = self.server.frames[0][0].hex()
        self.assertEqual(
            frame,
            PINNED_FRAME_HEX,
            "the egress header changed: update BatchHeader / for_each_chunk and "
            "the pinned literal in message/response.rs together",
        )


if __name__ == "__main__":
    unittest.main()
