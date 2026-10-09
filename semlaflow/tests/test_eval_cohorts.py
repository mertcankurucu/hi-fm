"""Released checkpoints are evaluated only on a prepared manifest with the reported split membership."""
import unittest
from unittest.mock import patch

from hifm_eval import protocol as P

QM9 = dict(qm9_ids=[11, 12, 13, 14], splits=dict(train=[0, 1], val=[2], test=[3]))
SHARD = dict(name="005.h5", sha256="s", n_atoms=5, n_rows=4, split_counts=dict(train=2, val=1, test=1),
             split_sha256=dict(train="a", val="b", test="c"), molecule_id_sha256=dict(train="d", val="e", test="f"))


class Membership(unittest.TestCase):
    def test_qm9_ignores_local_pack_and_provenance(self):
        local = dict(QM9, pack_sha256="local", preparation_software=dict(numpy="1"), manifest_sha256="local")
        cluster = dict(QM9, pack_sha256="cluster", manifest_sha256="cluster")
        self.assertEqual(P.membership_digest("qm9", local), P.membership_digest("qm9", cluster))
        moved = dict(QM9, splits=dict(train=[0], val=[1, 2], test=[3]))
        self.assertNotEqual(P.membership_digest("qm9", moved), P.membership_digest("qm9", QM9))

    def test_geom_ignores_paths_but_not_shard_content(self):
        local = dict(source_root_at_creation="local/geom", canonical_split=dict(path="local/split.npz"),
                     shards=[dict(SHARD, size_bytes=1, splits=dict(train="x.npy"))])
        cluster = dict(source_root_at_creation="cluster/geom", canonical_split=dict(path="cluster/split.npz"),
                       shards=[dict(SHARD, size_bytes=1, splits=dict(train="y.npy"))])
        self.assertEqual(P.membership_digest("geom", local), P.membership_digest("geom", cluster))
        moved = dict(cluster, shards=[dict(SHARD, split_sha256=dict(SHARD["split_sha256"], test="z"))])
        self.assertNotEqual(P.membership_digest("geom", moved), P.membership_digest("geom", cluster))
        reexported = dict(cluster, shards=[dict(SHARD, sha256="other")])  # rows index other data
        self.assertNotEqual(P.membership_digest("geom", reexported), P.membership_digest("geom", cluster))


class CohortMatch(unittest.TestCase):
    def setUp(self):
        membership = P.membership_digest("qm9", QM9)
        self.entry = dict(manifest_sha256="local", membership_sha256=membership)
        pins = patch.dict(P.PAPER_MEMBERSHIP_SHA256["qm9"], {"10pct": membership})
        pins.start()
        self.addCleanup(pins.stop)

    def test_own_checkpoint_on_its_manifest(self):
        self.assertEqual(P.cohort_match("qm9", "25pct", "local", self.entry), "manifest")

    def test_released_checkpoint_on_locally_prepared_manifest(self):
        reported = P.PAPER_MANIFEST_SHA256["qm9"]["10pct"]
        self.assertEqual(P.cohort_match("qm9", "10pct", reported, self.entry), "paper-membership")

    def test_rejections(self):
        reported = P.PAPER_MANIFEST_SHA256["qm9"]
        self.assertIsNone(P.cohort_match("qm9", "10pct", reported["25pct"], self.entry))  # another fraction's model
        self.assertIsNone(P.cohort_match("qm9", "10pct", "unknown", self.entry))  # neither local nor reported
        other = dict(self.entry, membership_sha256="other")
        self.assertIsNone(P.cohort_match("qm9", "10pct", reported["10pct"], other))  # different membership
        self.assertIsNone(P.cohort_match("qm9", "25pct", reported["25pct"], self.entry))  # not the reported 25%


if __name__ == "__main__":
    unittest.main()
