"""CPU coverage of the wiring of the penalty pool into the scheduler, the sampler and
the EAGLE verify (see srt/sampling/penalties.py).

Ported from the upstream tests of #52054 (`test_verify_penalty_paths.py`,
`test_verify_penalty_commit.py`), narrowed to the wiring this tree has: no DFlash
cases (that algorithm keeps penaltylib), and the EAGLE case asserts the chain reading
of the draft block, since the wiring is closed to ``topk == 1``. Upstream used pytest
and its own newer `EagleVerifyInput`; this is unittest with this tree's stand-ins.

The `sglang.srt.speculative` and `sampling_batch_info` import chains need the kernel
registry (sgl_kernel, triton), which a source-only checkout may not have; those cases
skip where it is missing. The pool-level cases -- the index lifecycle, and histories
staying with their requests through a filter and a merge -- run anywhere.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.sampling.penalties import (
    PenaltyStatusPool,
    StepPenalties,
    get_penalty_pool,
    retire_request,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

try:  # the srt import chain: needs the compiled kernel registry
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.speculative import eagle_utils

    KERNEL_REGISTRY = True
except Exception:  # pragma: no cover - depends on the box
    SamplingBatchInfo = eagle_utils = None
    KERNEL_REGISTRY = False

VOCAB_SIZE = 16
DEVICE = "cpu"
ROOT, REPEAT, BONUS = 9, 5, 6


def _params(**kwargs):
    stop_token_ids = kwargs.get("stop_token_ids")
    return SimpleNamespace(
        frequency_penalty=kwargs.get("frequency_penalty", 0.0),
        presence_penalty=kwargs.get("presence_penalty", 0.0),
        repetition_penalty=kwargs.get("repetition_penalty", 1.0),
        min_new_tokens=kwargs.get("min_new_tokens", 0),
        stop_token_ids=None if stop_token_ids is None else set(stop_token_ids),
    )


def _req(num=1, output_ids=(), **sampling_params):
    return SimpleNamespace(
        rid=f"r{num}",
        penalty_index=None,
        output_ids=list(output_ids),
        sampling_params=_params(**sampling_params),
        eos_token_ids=None,
        tokenizer=SimpleNamespace(eos_token_id=None, additional_stop_token_ids=None),
    )


def _pool_at(vocab_size=VOCAB_SIZE):
    return PenaltyStatusPool(vocab_size, DEVICE)


def _admit(pool, req):
    """An extend admission: take a row, replay what the request already emitted."""
    pool.alloc([req])
    pool.reset_history([req])


def _admitted(reqs):
    pool = PenaltyStatusPool(VOCAB_SIZE, DEVICE)
    pool.alloc(reqs)
    pool.reset_history(reqs)
    return pool


def _counts(pool, reqs):
    """Each request's committed counts, read back from a frequency penalty of 1."""
    tables = pool.live_tables()
    return [
        tables.counts[req.penalty_index, :].tolist()
        + [tables.lens[req.penalty_index].item()]
        for req in reqs
    ]


class TestIndexLifecycle(CustomTestCase):
    """alloc at admission, free at exit, and what a deployment without a pool does."""

    def test_retire_gives_the_index_back(self):
        pool = _admitted([_req(1, frequency_penalty=1.0, output_ids=[ROOT])])
        penalized = _req(2, frequency_penalty=1.0)
        pool.alloc([penalized])
        index = penalized.penalty_index
        self.assertIsNotNone(index)

        with mock.patch(
            "sglang.srt.runtime_context.get_context",
            return_value=SimpleNamespace(
                resources=SimpleNamespace(buffers={"penalty_status_pool": pool})
            ),
        ):
            retire_request(penalized)
        self.assertIsNone(penalized.penalty_index)
        self.assertIn(index, pool.free_indices)

    def test_retire_of_an_unpenalized_request_is_a_no_op(self):
        with mock.patch(
            "sglang.srt.runtime_context.get_context",
            side_effect=AssertionError("the pool was never built"),
        ):
            retire_request(_req(3))  # no penalty_index -> never reaches the pool
            retire_request(SimpleNamespace(rid="r4"))  # an attribute-free stand-in

    def test_the_pool_is_the_processes_persistent_resource(self):
        from sglang.srt.runtime_context import get_context

        pool = get_penalty_pool(VOCAB_SIZE, DEVICE)
        self.assertIs(pool, get_penalty_pool(VOCAB_SIZE, DEVICE))
        self.assertIs(get_context().resources.buffers["penalty_status_pool"], pool)
        with self.assertRaises(RuntimeError):
            get_penalty_pool(VOCAB_SIZE + 1, DEVICE)  # a second head, not a reshape


class TestHistoryIsRequestLocal(CustomTestCase):
    """What filter_batch / merge_batch do to a batch, and what they do not have to do
    to the histories: the rows are addressed by the request, so they move with it."""

    def test_filter_and_merge_keep_each_request_counts(self):
        a = _req(1, frequency_penalty=1.0, output_ids=[ROOT, ROOT])
        b = _req(2, frequency_penalty=1.0, output_ids=[REPEAT])
        pool = _admitted([a, b])
        before = _counts(pool, [a, b])

        # ScheduleBatch.filter_batch drops row 0 and reindexes; merge_batch then appends
        # a third request. Neither touches the penalty state.
        running = [b]
        step = StepPenalties.build(running, pool)
        step.commit(torch.tensor([[BONUS, 0, 0]]), torch.tensor([[True, False, False]]))
        merged = running + [_req(3, frequency_penalty=1.0, output_ids=[REPEAT])]
        pool.alloc(merged)  # a re-admission replays; a new request takes a free row
        pool.reset_history(merged)
        after = _counts(pool, merged)

        self.assertEqual(after[0][:VOCAB_SIZE], before[1][:VOCAB_SIZE])
        self.assertEqual(after[0][ROOT], 0)
        self.assertEqual(after[0][REPEAT], 1)
        self.assertEqual(after[1][:VOCAB_SIZE], before[1][:VOCAB_SIZE])  # untouched
        self.assertEqual(after[1][BONUS], 0)  # the reset replay, not the committed run

    def test_a_penalized_request_in_the_middle_of_a_batch(self):
        # StepPenalties carries the batch positions of the penalized rows, so the
        # penalties land in that request's block and nowhere else.
        neutral = _req(1)
        penalized = _req(2, frequency_penalty=1.0, output_ids=[ROOT])
        pool = _admitted([neutral, penalized])
        step = StepPenalties.build([neutral, penalized], pool)
        additive, scaling = step.logit_penalties()
        self.assertEqual(additive[0].count_nonzero().item(), 0)
        self.assertEqual(additive[1, ROOT].item(), -1.0)
        self.assertIsNone(scaling)  # no request of the step repeats

    def test_scaling_row_of_an_unrepeating_request_stays_neutral(self):
        neutral = _req(1)
        repeat = _req(2, repetition_penalty=1.5, output_ids=[ROOT])
        pool = _admitted([neutral, repeat])
        _, scaling = StepPenalties.build([neutral, repeat], pool).logit_penalties()
        self.assertTrue(torch.equal(scaling[0], torch.ones(VOCAB_SIZE)))
        self.assertEqual(scaling[1, ROOT].item(), 1.5)

    def test_release_gives_the_row_back_and_replay_refills_it(self):
        # Thegrid's leak: alloc, then the retraction / terminal-OOM / abort release,
        # left the index on the request and the row live, so every released request
        # grew the tables by a row. Release takes the row back with the KV cache; the
        # next admission replays whatever output_ids the request kept.
        pool = _pool_at()
        a = _req(1, frequency_penalty=1.0, output_ids=[ROOT, ROOT])
        b = _req(2, frequency_penalty=1.0, output_ids=[REPEAT])
        _admit(pool, a)
        _admit(pool, b)
        StepPenalties.build([a], pool).commit(
            torch.tensor([BONUS])
        )  # host never saw it
        index, other = a.penalty_index, b.penalty_index
        self.assertEqual(pool.num_indices, 2)

        with mock.patch(
            "sglang.srt.runtime_context.get_context",
            return_value=SimpleNamespace(
                resources=SimpleNamespace(buffers={"penalty_status_pool": pool})
            ),
        ):
            retire_request(a)  # what release_kv_cache does
        self.assertIsNone(a.penalty_index)
        self.assertEqual(pool.free_indices, [index])  # not all free: rows kept
        self.assertEqual(pool.num_indices, 2)

        again = _req(3, frequency_penalty=1.0, output_ids=[ROOT, ROOT, REPEAT])
        _admit(pool, again)
        self.assertEqual(again.penalty_index, index)  # reused, no growth
        self.assertEqual(pool.num_indices, 2)
        additive, _ = StepPenalties.build([again], pool).logit_penalties()
        self.assertEqual(additive[0, ROOT].item(), -2.0)  # the retained output
        self.assertEqual(additive[0, REPEAT].item(), -1.0)  # what the host caught up to
        self.assertEqual(additive[0, BONUS].item(), 0.0)  # the token that never made it

        # Releasing every live row drops the tables; the next request starts at 0.
        with mock.patch(
            "sglang.srt.runtime_context.get_context",
            return_value=SimpleNamespace(
                resources=SimpleNamespace(buffers={"penalty_status_pool": pool})
            ),
        ):
            retire_request(again)
            retire_request(b)
        self.assertEqual(pool.num_indices, 0)
        self.assertNotEqual(index, other)  # the two requests had their own rows
        self.assertIsNone(pool.live_tables())  # nothing live: the tables are gone
        fresh = _req(4, frequency_penalty=1.0, output_ids=[REPEAT])
        _admit(pool, fresh)
        self.assertEqual(fresh.penalty_index, 0)


@unittest.skipUnless(
    KERNEL_REGISTRY, "the srt speculative chain needs the kernel registry"
)
class TestVerifyWiring(CustomTestCase):
    """The penalty stage of ``eagle_sample``, through this tree's own call shape."""

    def _verify_input(self, block):
        width = len(block[0])
        return SimpleNamespace(
            draft_token=torch.tensor(block),
            draft_token_num=width,
            max_tree_depth=width,
            tree_topk=1,
            retrieve_index=torch.arange(width, dtype=torch.int32).view(1, width),
            retrieve_next_token=torch.tensor(
                [[i + 1 if i + 1 < width else -1 for i in range(width)]]
            ),
            retrieve_next_sibling=torch.full((1, width), -1),
        )

    def _batch(self, step, logit_bias=None):
        return SimpleNamespace(
            device=DEVICE,
            seq_lens=torch.tensor([4], dtype=torch.int64),
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            sampling_info=SimpleNamespace(
                step_penalties=step,
                acc_additive_penalties=None,
                acc_scaling_penalties=None,
                logit_bias=logit_bias,
                is_all_greedy=True,
                temperatures=torch.ones(1, 1),
                top_ks=torch.tensor([10**9], dtype=torch.int32),
                top_ps=torch.ones(1),
                min_ps=torch.zeros(1),
                need_top_p_sampling=False,
                need_top_k_sampling=False,
                need_min_p_sampling=False,
            ),
        )

    def test_eagle_sample_penalizes_each_row_by_its_own_path(self):
        # Chain [root, repeat, root, repeat] over a history of one root: row j is the
        # state non-speculative decoding would have at that depth, the root column not
        # counted twice because the commit already counted it. The logit bias of +1
        # rides along to show where the penalty block sits: penalties first, then the
        # bias, then the grammar mask -- this function's existing order, untouched.
        req = _req(1, frequency_penalty=1.0, output_ids=[ROOT])
        pool = _admitted([req])
        step = StepPenalties.build([req], pool)
        block = [[ROOT, REPEAT, ROOT, REPEAT]]
        order = []
        grammar_mask = SimpleNamespace(apply=lambda t: order.append("grammar"))

        def fake_verify(**kwargs):
            order.append("accept")
            # The real verifier writes this buffer; eagle_utils allocates it with
            # torch.empty, so a mock that leaves it alone returns uninitialized ints.
            kwargs["accept_token_num"].zero_()
            return (
                kwargs["predicts"],
                kwargs["accept_index"],
                kwargs["accept_token_num"],
            )

        logits = torch.zeros(len(block[0]), VOCAB_SIZE)
        with mock.patch.object(
            eagle_utils, "verify_tree_greedy_func", side_effect=fake_verify
        ):
            predict, accept_lens, accept_index = eagle_utils.eagle_sample(
                self._verify_input(block),
                self._batch(step, logit_bias=torch.ones(1, VOCAB_SIZE)),
                SimpleNamespace(next_token_logits=logits),
                grammar_mask,
            )
        self.assertEqual(order, ["grammar", "accept"])  # penalized before both
        self.assertEqual(
            logits[:, [ROOT, REPEAT]].tolist(),
            [[0.0, 1.0], [0.0, 0.0], [-1.0, 0.0], [-1.0, -1.0]],
        )
        self.assertEqual(accept_lens.tolist(), [1])  # drafts (0) + the bonus token
        self.assertEqual(accept_index.shape[0], len(block))
        self.assertEqual(predict.device, logits.device)

    def test_a_step_without_a_logit_bias_leaves_the_values_at_the_penalty_numbers(self):
        # The same block with no bias: what the rows were penalized with, exactly.
        req = _req(1, frequency_penalty=1.0, output_ids=[ROOT])
        pool = _admitted([req])
        step = StepPenalties.build([req], pool)
        block = [[ROOT, REPEAT, ROOT, REPEAT]]
        logits = torch.zeros(len(block[0]), VOCAB_SIZE)
        step.apply_verify(logits, torch.tensor(block))
        self.assertEqual(
            logits[:, [ROOT, REPEAT]].tolist(),
            [[-1.0, 0.0], [-1.0, -1.0], [-2.0, -1.0], [-2.0, -2.0]],
        )

    def test_commit_counts_the_accepted_rows_only(self):
        req = _req(1, frequency_penalty=1.0)
        pool = _admitted([req])
        predict = torch.tensor([ROOT, REPEAT, BONUS, BONUS])
        accept_index = torch.tensor([[0, 1, -1, -1]], dtype=torch.int32)
        info = SimpleNamespace(step_penalties=StepPenalties.build([req], pool))
        eagle_utils.commit_accept_tokens_to_penalties(info, predict, accept_index)
        counts = pool.live_tables().counts[req.penalty_index]
        self.assertEqual(counts[ROOT].item(), 1)
        self.assertEqual(counts[REPEAT].item(), 1)
        self.assertEqual(counts[BONUS].item(), 0)  # the -1 rows, gathered to row 0
        self.assertEqual(pool.live_tables().lens[req.penalty_index].item(), 2)

    def test_a_batch_without_penalties_applies_and_commits_nothing(self):
        req = _req(1)
        pool = _admitted([req])
        self.assertIsNone(StepPenalties.build([req], pool))
        eagle_utils.commit_accept_tokens_to_penalties(
            SimpleNamespace(step_penalties=None),
            torch.tensor([1, 2]),
            torch.tensor([[0, -1]], dtype=torch.int32),
        )
        self.assertEqual(pool.num_indices, 0)

    def test_forward_copy_carries_the_step_and_drops_the_orchestrator(self):
        req = _req(1, frequency_penalty=1.0)
        pool = _admitted([req])
        step = StepPenalties.build([req], pool)
        info = SamplingBatchInfo(
            temperatures=torch.ones(1, 1),
            top_ps=torch.ones(1),
            top_ks=torch.tensor([10**9], dtype=torch.int32),
            min_ps=torch.zeros(1),
            is_all_greedy=True,
            is_any_greedy=True,
            need_top_p_sampling=False,
            need_top_k_sampling=False,
            need_min_p_sampling=False,
            vocab_size=VOCAB_SIZE,
            device=DEVICE,
            penalizer_orchestrator=mock.MagicMock(is_required=True),
        )
        copied = info.copy_for_forward(step_penalties=step)
        self.assertIsNone(copied.penalizer_orchestrator)
        self.assertIs(copied.step_penalties, step)
        self.assertIsNone(info.copy_for_forward().step_penalties)


if __name__ == "__main__":
    unittest.main()
