"""CPU coverage of per-row speculative-verify penalties (see srt/sampling/penalties.py).

The reference is the same one upstream's kernel test uses: a row must come out exactly
as non-speculative decoding would leave it -- the request's own history, then the
tokens above it on its own path credited one at a time, then its logits penalized. The
upstream test (`test_verify_penalties.py`) drives that reference through the CUDA
kernel; this file drives the torch fallback, which is the same arithmetic and runs
without a device. Both must agree bit for bit, which is what the CUDA case checks.

Two deviations from upstream's file, both environmental: `unittest` instead of `pytest`
parametrize (this box has no pytest), and the reference applies the penalty the way
`SamplingBatchInfo._apply_pre_grammar_logits_transforms` does, because importing that
module needs the kernel registry. The requests, the vocab size and the out-of-vocab
draft tokens are upstream's.
"""

import random
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.sampling.penalties import (
    PenaltyStatusPool,
    StepPenalties,
    apply_scaling_penalties,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

VOCAB_SIZE = 5000
DEVICE = "cpu"
DTYPES = [torch.float32, torch.bfloat16, torch.float16]
ROOT, REPEAT, OTHER, FAR = 7, 11, 5, 2100


def _params(**kwargs):
    stop_token_ids = kwargs.get("stop_token_ids")
    return SimpleNamespace(
        frequency_penalty=kwargs.get("frequency_penalty", 0.0),
        presence_penalty=kwargs.get("presence_penalty", 0.0),
        repetition_penalty=kwargs.get("repetition_penalty", 1.0),
        min_new_tokens=kwargs.get("min_new_tokens", 0),
        stop_token_ids=None if stop_token_ids is None else set(stop_token_ids),
    )


def _req(output_ids=(), **sampling_params):
    return SimpleNamespace(
        penalty_index=None,
        output_ids=list(output_ids),
        sampling_params=_params(**sampling_params),
        eos_token_ids=None,
        tokenizer=SimpleNamespace(eos_token_id=None, additional_stop_token_ids=None),
    )


def _requests():
    """Every penalty kind, a request with none, out-of-vocab stop ids, stop sets of
    different sizes (upstream's set)."""
    return [
        _req([FAR, FAR, 2100], frequency_penalty=0.7),
        _req([], frequency_penalty=0.0),
        _req(
            [4999, REPEAT] + list(range(100, VOCAB_SIZE, 50)),
            presence_penalty=0.4,
            repetition_penalty=1.3,
        ),
        _req(
            [3, 3],
            min_new_tokens=4,
            stop_token_ids=[REPEAT, 4100, VOCAB_SIZE + 5],
            repetition_penalty=0.8,
        ),
        _req(
            [FAR, REPEAT, REPEAT, REPEAT],
            frequency_penalty=0.3,
            presence_penalty=0.2,
            repetition_penalty=1.1,
            min_new_tokens=6,
            stop_token_ids=[REPEAT, FAR, 4999],
        ),
    ]


def _chain(width):
    """parent[a] = a - 1: the top-k=1 chain, node 0 the root."""
    return list(range(-1, width - 1))


def _parents_to_links(parents):
    width = len(parents)
    next_child, next_sibling = [-1] * width, [-1] * width
    last_child = {}
    for a in range(1, width):
        p = parents[a]
        if p < 0:
            continue
        if p in last_child:
            next_sibling[last_child[p]] = a
        else:
            next_child[p] = a
        last_child[p] = a
    return next_child, next_sibling


def _random_parents(width, rng):
    """parent[a] < a, so node 0 is the root; one node may sit off the tree."""
    parents = [-1] + [rng.randrange(a) for a in range(1, width)]
    if width > 2 and rng.random() < 0.5:
        parents[rng.randrange(1, width)] = -1
    return parents


def _random_tokens(width, rng):
    # Few distinct ids, so paths repeat tokens; some ids fall outside the vocab.
    choices = [ROOT, REPEAT, OTHER, FAR, 4100, 4999, -1, VOCAB_SIZE + 3]
    return [rng.randrange(VOCAB_SIZE)] + [rng.choice(choices) for _ in range(width - 1)]


def _admitted(reqs):
    pool = PenaltyStatusPool(VOCAB_SIZE, DEVICE)
    pool.alloc(reqs)
    pool.reset_history(reqs)
    return pool


def _penalize(row, step):
    """A row as `_apply_pre_grammar_logits_transforms` leaves it: in place, so the
    addition and the division round through the logits' own dtype."""
    additive, scaling = step.logit_penalties()
    if additive is not None:
        row.add_(additive)
    if scaling is not None:
        apply_scaling_penalties(row, scaling)
    return row


def _decode_one_token_at_a_time(logits_row, req, path):
    """`logits_row` as non-spec decoding penalizes it after `req`'s output and `path`,
    one committed token per step (upstream's reference)."""
    decoded = SimpleNamespace(**{**vars(req), "penalty_index": None, "output_ids": []})
    pool = _admitted([decoded])
    for token in list(req.output_ids) + list(path):
        step = StepPenalties.build([decoded], pool)
        if step is not None:
            step.commit(torch.tensor([token]))
    row = logits_row.clone()[None]
    step = StepPenalties.build([decoded], pool)
    if step is None:  # a request with no penalties is left exactly as it was
        return row[0]
    return _penalize(row, step)[0]


def _expected(logits, reqs, tokens, parents):
    """Each verify row as `_decode_one_token_at_a_time` gives it, over its path from
    the root (exclusive) to its node."""
    expected = logits.clone()
    width = len(tokens[0])
    for b, req in enumerate(reqs):
        for j in range(width):
            path = []
            a = j
            while parents[b][a] >= 0:
                path.insert(0, tokens[b][a])
                a = parents[b][a]
            expected[b * width + j] = _decode_one_token_at_a_time(
                logits[b * width + j], req, path
            )
    return expected


def _setup(dtype, width, tree, seed, reqs=None):
    rng = random.Random(seed)
    reqs = _requests() if reqs is None else reqs
    pool = _admitted(reqs)
    step = StepPenalties.build(reqs, pool)
    parents = [_random_parents(width, rng) if tree else _chain(width) for _ in reqs]
    tokens = [_random_tokens(width, rng) for _ in reqs]
    links = [_parents_to_links(p) for p in parents]
    gen = torch.Generator().manual_seed(seed)
    logits = (torch.randn(len(reqs) * width, VOCAB_SIZE, generator=gen) * 4).to(dtype)
    kwargs = {}
    if tree:
        kwargs = dict(
            next_child=torch.tensor([l[0] for l in links]),
            next_sibling=torch.tensor([l[1] for l in links]),
        )
    return SimpleNamespace(
        reqs=reqs,
        pool=pool,
        step=step,
        parents=parents,
        tokens=tokens,
        draft_tokens=torch.tensor(tokens),
        logits=logits,
        kwargs=kwargs,
    )


def _assert_bitwise(actual, expected):
    """Bit patterns, so -0.0 and +0.0 count as different (upstream's check)."""
    bits = {
        torch.float32: torch.int32,
        torch.bfloat16: torch.int16,
        torch.float16: torch.int16,
    }
    assert actual.dtype == expected.dtype
    as_bits, want_bits = bits[actual.dtype], bits[expected.dtype]
    if not torch.equal(actual.view(as_bits), expected.view(want_bits)):
        bad = (actual.view(as_bits) != expected.view(want_bits)).nonzero()[:4]
        where = ", ".join(
            f"[{r},{c}] {actual[r, c].item()!r} != {expected[r, c].item()!r}"
            for r, c in bad.tolist()
        )
        raise AssertionError(f"differing entries: {where}")


class TestVerifyRowsMatchSequential(CustomTestCase):
    def _check(self, dtype, width, tree, seed):
        case = _setup(dtype, width, tree, seed)
        expected = _expected(case.logits, case.reqs, case.tokens, case.parents)
        logits = case.logits.clone()
        case.step.apply_verify(logits, case.draft_tokens, **case.kwargs)
        _assert_bitwise(logits, expected)

    def test_chain_widths(self):
        for width in (1, 2, 4, 8):
            with self.subTest(width=width):
                self._check(torch.float32, width, False, width)

    def test_tree_shapes(self):
        for width in (1, 4, 8):
            with self.subTest(width=width):
                self._check(torch.float32, width, True, width)

    def test_dtypes(self):
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                self._check(dtype, 8, True, 3)

    def test_rows_of_a_wide_batch(self):
        reqs = _requests() * 24
        for i, req in enumerate(reqs):
            req.penalty_index = None
            rng = random.Random(i)
            req.output_ids = [
                rng.choice([ROOT, REPEAT, FAR, 4999]) for _ in range(i % 9)
            ]
        case = _setup(torch.bfloat16, 12, True, 7, reqs=reqs)
        expected = _expected(case.logits, case.reqs, case.tokens, case.parents)
        logits = case.logits.clone()
        case.step.apply_verify(logits, case.draft_tokens, **case.kwargs)
        _assert_bitwise(logits, expected)


class TestFirstSampleAndRounds(CustomTestCase):
    """The behaviour the relaxed snapshot got wrong, in the shape the worker uses it.

    A verify block scores the root and the drafts above it; ``predict`` holds the
    target's own token for every row, so the accepted run is the target tokens of the
    accepted rows -- the drafts the round confirmed plus the bonus token that will seed
    the next round. The root itself was committed when the prefill sampled it.
    """

    def _pool_step(self, req):
        pool = _admitted([req])
        return pool, StepPenalties.build([req], pool)

    def _verify(self, pool, req, candidates):
        logits = torch.zeros(len(candidates[0]), VOCAB_SIZE)
        StepPenalties.build([req], pool).apply_verify(logits, torch.tensor(candidates))
        return logits

    def test_prefill_sample_is_counted_before_the_first_verify(self):
        # The prefill sample IS the first verify's root: ModelRunner.sample committed
        # it, so the root row is penalized for it and its column is not penalized
        # twice by the path.
        req = _req(frequency_penalty=1.0)
        pool, prefill = self._pool_step(req)
        prefill.commit(torch.tensor([ROOT]))  # what ModelRunner.sample does
        logits = self._verify(pool, req, [[ROOT, REPEAT, OTHER, REPEAT]])
        self.assertEqual(logits[0, ROOT].item(), -1.0)  # counted once, by the commit
        self.assertEqual(logits[0, REPEAT].item(), 0.0)  # below this row on the path
        self.assertEqual(logits[1, REPEAT].item(), -1.0)  # this row's own path token
        self.assertEqual(logits[3, REPEAT].item(), -2.0)  # twice: nodes 1 and 2
        self.assertEqual(logits[3, ROOT].item(), -1.0)
        self.assertEqual(logits[2, OTHER].item(), -1.0)

    def test_accepted_run_reaches_the_next_verify_without_the_host(self):
        # output_ids never moves here: the tables are the only history, which is what
        # makes the count immediate under overlap.
        req = _req(frequency_penalty=1.0, min_new_tokens=4, stop_token_ids=[OTHER])
        pool, step = self._pool_step(req)
        step.commit(torch.tensor([ROOT]))
        predict = torch.tensor([REPEAT, OTHER, FAR, 3])  # the target's own tokens
        accept_index = torch.tensor([[0, 1, -1, -1]], dtype=torch.int32)
        step.commit(predict[accept_index.clamp(min=0)], accept_mask=accept_index >= 0)
        tables = pool.live_tables()
        row = req.penalty_index
        self.assertEqual(
            [tables.counts[row, t].item() for t in (ROOT, REPEAT, OTHER, FAR)],
            [1, 1, 1, 0],
        )
        self.assertEqual(tables.lens[row].item(), 3)

        # The next round's root (OTHER, the bonus) is already counted, and the accepted
        # draft reached the rows below it. Three of four min_new_tokens are paid, so the
        # stop still masks the root row and the row's own depth pays the last one.
        logits = self._verify(pool, req, [[OTHER, REPEAT, REPEAT, 3]])
        self.assertTrue(torch.isneginf(logits[0, OTHER]))  # 3 of 4 committed
        self.assertEqual(logits[1, OTHER].item(), -1.0)  # this row's depth paid it
        self.assertEqual(logits[0, REPEAT].item(), -1.0)
        self.assertEqual(logits[1, REPEAT].item(), -2.0)
        self.assertFalse(torch.isneginf(logits[0, FAR]))  # a rejected draft

    def test_stop_mask_boundary_moves_with_row_depth(self):
        # min_new_tokens is paid by the committed length plus the row's own depth, so
        # the stop unblocks partway down one verify block.
        req = _req(min_new_tokens=3, stop_token_ids=[OTHER])
        pool, step = self._pool_step(req)
        step.commit(
            torch.tensor([[ROOT, REPEAT, OTHER]], dtype=torch.int64),
            torch.tensor([[True, False, False]]),
        )
        logits = self._verify(pool, req, [[ROOT, 1, 2, 3]])
        self.assertTrue(torch.isneginf(logits[0, OTHER]))  # 1 of 3 committed
        self.assertTrue(torch.isneginf(logits[1, OTHER]))  # this row's depth: 2 of 3
        self.assertFalse(torch.isneginf(logits[2, OTHER]))  # 3 of 3 paid
        self.assertFalse(torch.isneginf(logits[3, OTHER]))

    def test_rejected_tail_is_not_committed(self):
        # Only the accepted front of the block is counted: the rest of `predict` holds
        # tokens for drafts this round turned down, and an unaccepted slot of a gathered
        # run holds whatever the gather left in it.
        params = dict(frequency_penalty=2.0, repetition_penalty=1.25)
        req = _req(**params)
        pool, step = self._pool_step(req)
        step.commit(torch.tensor([ROOT]))
        candidates = [[ROOT, REPEAT, REPEAT, OTHER]]
        self._verify(pool, req, candidates)  # the block whose tail is rejected
        step.commit(
            torch.tensor([[REPEAT, OTHER, FAR, 3]], dtype=torch.int64),
            torch.tensor([[True, False, False, False]]),
        )
        again = self._verify(pool, req, candidates)
        # Every row is what the sequential reference gives for the history this round
        # left behind, counted once each and scaled once on top of that.
        for depth in range(4):
            self.assertTrue(
                torch.equal(
                    again[depth],
                    _decode_one_token_at_a_time(
                        torch.zeros(VOCAB_SIZE),
                        _req(output_ids=[ROOT, REPEAT], **params),
                        candidates[0][1 : depth + 1],
                    ),
                ),
                f"depth {depth}",
            )

    def test_additive_lands_before_the_repetition_scaling(self):
        # 4 - 1 (history) - 1 (path) = 2, then one scaling by 2 -> 1, not 0.5: undoing
        # an applied scaling and scaling again is not this arithmetic.
        req = _req(frequency_penalty=1.0, repetition_penalty=2.0, output_ids=[REPEAT])
        pool, step = self._pool_step(req)
        logits = torch.full((2, VOCAB_SIZE), 4.0)
        step.apply_verify(logits, torch.tensor([[ROOT, REPEAT]]))
        self.assertEqual(logits[1, REPEAT].item(), 1.0)

    def test_a_neutral_row_in_a_penalized_batch_keeps_its_logits(self):
        # Only the rows of penalized requests move: the step was built with one entry
        # and the block positions of the other request are filled with no penalty.
        penalized = _req(frequency_penalty=1.0, output_ids=[REPEAT])
        neutral = _req()
        pool = _admitted([penalized, neutral])
        step = StepPenalties.build([penalized, neutral], pool)
        logits = torch.zeros(8, VOCAB_SIZE)
        step.apply_verify(logits, torch.tensor([[REPEAT, REPEAT, 2, 3]] * 2))
        self.assertEqual(logits[0, REPEAT].item(), -1.0)  # the history: the root is it
        self.assertEqual(logits[3, REPEAT].item(), -2.0)  # plus one path occurrence
        for row in range(4, 8):  # the neutral request's block is exactly as it was
            self.assertEqual(logits[row, REPEAT].item(), 0.0)


class TestGate(CustomTestCase):
    """Which batches the pool owns. Disaggregation is excluded, both roles: the decode
    side gets its first output token from another process, so these tables would start
    from an empty history with a token already committed."""

    def _enabled(
        self,
        algorithm,
        arch="Qwen4ExpForConditionalGeneration",
        model_path="/m",
        topk=1,
        draft_path=None,
        disaggregation="null",
    ):
        from unittest import mock

        from sglang.srt.sampling.penalties import owned_by_penalty_pool
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        batch = SimpleNamespace(
            spec_algorithm=(
                None
                if algorithm is None
                else SpeculativeAlgorithm.from_string(algorithm)
            ),
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=[arch]),
                model_path=model_path,
            ),
        )
        spec = SimpleNamespace(
            speculative_eagle_topk=topk,
            speculative_draft_model_path=(
                model_path if draft_path is None else draft_path
            ),
        )
        disagg = SimpleNamespace(disaggregation_mode=disaggregation)
        with mock.patch(
            "sglang.srt.runtime_context.get_spec", return_value=spec
        ), mock.patch("sglang.srt.runtime_context.get_disagg", return_value=disagg):
            return owned_by_penalty_pool(batch)

    def test_the_maintained_recipe(self):
        for topk in (1, None):  # None is the default, a chain
            self.assertTrue(self._enabled("EAGLE", topk=topk))

    def test_pd_stays_on_penaltylib(self):
        for mode in ("prefill", "decode"):
            with self.subTest(mode=mode):
                self.assertFalse(self._enabled("EAGLE", disaggregation=mode))

    def test_everything_else_keeps_penaltylib(self):
        model = "Qwen4ExpForConditionalGeneration"
        self.assertFalse(self._enabled("EAGLE", topk=4))
        self.assertFalse(self._enabled("EAGLE", draft_path="/other"))
        self.assertFalse(self._enabled("EAGLE3"))
        self.assertFalse(self._enabled("FROZEN_KV_MTP"))
        self.assertFalse(self._enabled("STANDALONE"))
        self.assertFalse(self._enabled("NGRAM"))
        self.assertFalse(self._enabled("DFLASH"))
        self.assertFalse(self._enabled(None))
        self.assertFalse(self._enabled("EAGLE", arch="Qwen3NextForCausalLM"))

    def test_a_batch_with_no_spec_config_is_not_owned(self):
        # Called from SamplingBatchInfo.from_schedule_batch, which every deployment
        # builds: the cheap checks come first, so a plain (non-spec) batch never reads
        # the disaggregation or spec config.
        from unittest import mock

        from sglang.srt.sampling.penalties import owned_by_penalty_pool

        batch = SimpleNamespace(
            spec_algorithm=None,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    architectures=["Qwen4ExpForConditionalGeneration"]
                ),
                model_path="/m",
            ),
        )
        with mock.patch(
            "sglang.srt.runtime_context.get_disagg", side_effect=AssertionError
        ):
            self.assertFalse(owned_by_penalty_pool(batch))

    def test_the_verify_kernel_capability_is_lazy_and_queried_once(self):
        # Upstream reads the sm_80 answer at import; that initializes CUDA in every
        # process that merely imports the module, before the device is bound. Here it
        # is taken on the first real CUDA verify, once, and a test can still pin the
        # torch path by setting the flag (which is how the ported kernel test does it).
        from unittest import mock

        from sglang.srt.sampling import penalties

        with mock.patch.object(
            penalties, "_has_verify_kernel", None
        ), mock.patch.object(penalties, "_is_cuda", True), mock.patch.object(
            penalties, "get_device_sm", return_value=120
        ) as queried:
            self.assertTrue(penalties.verify_kernel_supported())
            self.assertTrue(penalties.verify_kernel_supported())
        self.assertEqual(queried.call_count, 1)
        with mock.patch.object(
            penalties, "_has_verify_kernel", None
        ), mock.patch.object(penalties, "_is_cuda", False), mock.patch.object(
            penalties, "get_device_sm", side_effect=AssertionError
        ):
            self.assertFalse(penalties.verify_kernel_supported())
        with mock.patch.object(
            penalties, "_has_verify_kernel", False
        ), mock.patch.object(penalties, "get_device_sm", side_effect=AssertionError):
            self.assertFalse(penalties.verify_kernel_supported())


if __name__ == "__main__":
    unittest.main()
