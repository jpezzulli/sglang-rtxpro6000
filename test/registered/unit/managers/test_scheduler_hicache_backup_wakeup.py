"""A completed D2H backup reopens prefill admission even when the decode batch is unchanged.

Regression for penny-royal-sglang #182 (upstream sgl-project/sglang#54179, PR head
f6efd773ac0a7df49545e7b54761e9ff1f8c35cc). The scheduler poll site in
_get_new_batch_prefill_raw must clear batch_is_full when check_hicache_events
reports a completed device-to-host backup, so a request blocked by the full-batch
latch gets reconsidered without requiring the decode batch to change. A pending
backup and subsequent empty polls must not keep reopening the latch.

The fixture stops the walkthrough at the first real admission step
(policy.calc_priority) with a local sentinel, so the test exercises the actual
scheduler/cache ordering without filling out the whole scheduler.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt import runtime_context as rc
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _ReachedAdmission(Exception):
    """Sentinel raised at the admission boundary to stop the walkthrough."""


class TestHiCacheBackupWakeup(CustomTestCase):
    def setUp(self):
        rc.reset_context()
        rc.publish(ServerArgs(model_path="dummy"), role="test")

    def tearDown(self):
        rc.reset_context()

    def _scheduler(self):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_hierarchical_cache = True
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        # A waiter is queued so the latch is the only thing blocking admission.
        waiter = Mock()
        waiter.finished.return_value = False
        s.waiting_queue = [waiter]
        s.chunked_req = None
        s.min_free_slots_delayer = None
        # Free capacity so the allocatable-rows gate never trips; that gate is
        # exercised by test_scheduler_held_row_admission, not here.
        s.get_num_allocatable_reqs = Mock(return_value=99)
        # The scheduler calls s.policy.calc_priority, a child mock, so the
        # sentinel must sit on the child, not the policy parent.
        s.policy = Mock()
        s.policy.calc_priority.side_effect = _ReachedAdmission
        s.tree_cache = Mock()
        return s

    def _latched_batch(self):
        batch = ScheduleBatch(reqs=[Mock()])
        batch.batch_is_full = True
        return batch

    def test_pending_write_keeps_latch(self):
        """No completed backup: the scheduler polls but the latch holds, no admission."""
        s = self._scheduler()
        s.tree_cache.check_hicache_events.return_value = False
        batch = self._latched_batch()

        result, batch = s._get_new_batch_prefill_raw(
            prefill_delayer_single_pass=None, running_batch=batch
        )
        self.assertIsNone(result)
        self.assertTrue(batch.batch_is_full)
        # The poll hook ran but reported no drained write...
        s.tree_cache.check_hicache_events.assert_called_once()
        # ...so admission is short-circuited before any real capacity work.
        s.policy.calc_priority.assert_not_called()

    def test_drained_write_reopens_admission(self):
        """Completed backup clears the latch and the real admission path runs once."""
        s = self._scheduler()
        s.tree_cache.check_hicache_events.return_value = True
        batch = self._latched_batch()

        with self.assertRaises(_ReachedAdmission):
            s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=batch
            )
        # The write-ack signal released the latch before the early return, so
        # policy.calc_priority runs against the same unchanged decode batch.
        self.assertFalse(batch.batch_is_full)
        s.policy.calc_priority.assert_called_once_with(s.waiting_queue, batch)

    def test_following_empty_poll_does_not_reopen(self):
        """On the SAME scheduler/batch: a drained write reopens once, a following
        empty poll does not keep reopening the latch."""
        s = self._scheduler()
        s.tree_cache.check_hicache_events.return_value = True
        batch = self._latched_batch()

        # First poll: drained backup ack releases the latch and reaches admission.
        with self.assertRaises(_ReachedAdmission):
            s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=batch
            )
        self.assertFalse(batch.batch_is_full)

        # Re-latch the same batch, clear only the policy call history, and flip
        # the hook to report nothing further ready.
        batch.batch_is_full = True
        s.policy.calc_priority.reset_mock()
        s.tree_cache.check_hicache_events.return_value = False

        result, batch = s._get_new_batch_prefill_raw(
            prefill_delayer_single_pass=None, running_batch=batch
        )
        self.assertIsNone(result)
        self.assertTrue(batch.batch_is_full)
        # The scheduler still polls the hook each step (twice total)...
        self.assertEqual(s.tree_cache.check_hicache_events.call_count, 2)
        # ...but the empty ack does not reopen admission.
        s.policy.calc_priority.assert_not_called()


if __name__ == "__main__":
    unittest.main()
