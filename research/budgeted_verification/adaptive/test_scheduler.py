import unittest

from evaluate import ProofScheduler, plan_queues, verify


class SchedulerTests(unittest.TestCase):
    def test_successful_source_receives_more_queries(self):
        groups = [(i,) for i in range(24)]
        queues = {"discarded": [(1., i, i+1) for i in range(0, 12, 2)],
                  "text": [(1., i, i+1) for i in range(12, 24, 2)]}

        def run(adaptive):
            state = ProofScheduler(queues, lambda u, v: int(u < 12), adaptive=adaptive)
            final, ledger, trace = verify(groups, state.candidates(), {}, state.answer, 6, 20)
            self.assertEqual(len(ledger), 6)
            self.assertEqual(sum(s["labels"] for s in state.stats.values()), 6)
            return sum(row["outcome"] == "accepted" for row in trace)

        self.assertEqual(run(False), 3)
        self.assertGreater(run(True), 3)

    def test_one_join_per_fragment_pair_and_raw_evidence_precedence(self):
        groups = [(0, 1), (2, 3), (4,)]
        owners = {u: i for i, group in enumerate(groups) for u in group}
        bank = {(0, 2): 4, (1, 3): 2, (0, 4): 1}
        queues = plan_queues(groups, owners, {(0, 2): .8}, bank, {p: .9 for p in bank},
                             [set(group) for group in groups], set(), 20)
        self.assertEqual(queues["discarded"], [(.8, 0, 2)])
        self.assertEqual(sum(map(len, queues.values())), 2)

    def test_rejected_proof_with_partial_positive_does_not_reward_source(self):
        groups = [(0, 1), (2, 3)]
        policy = ProofScheduler({"text": [(1., 0, 2)]}, lambda u, v: int(u == 0))
        final, ledger, trace = verify(groups, policy.candidates(), {}, policy.answer, 4, 20)
        self.assertEqual(final, groups)
        self.assertEqual(trace[0]["outcome"], "queried_nonmatch")
        self.assertGreater(len(ledger), 1)
        self.assertEqual(policy.stats["text"]["paid_proofs"], 0)


if __name__ == "__main__":
    unittest.main()
