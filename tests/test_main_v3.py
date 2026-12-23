import unittest

from src.inference.score_main_v3 import BUNDLE, DEFAULT_CHECKPOINT, DEFAULT_METADATA, MainV3Scorer


@unittest.skipUnless(DEFAULT_CHECKPOINT.exists(), "Requires the local inference bundle")
class BundleTest(unittest.TestCase):
    def test_frozen_score(self):
        features = BUNDLE / "features/main_v3"
        self.assertEqual(len(list(features.glob("*.pt"))), 615)
        scorer = MainV3Scorer(DEFAULT_CHECKPOINT, DEFAULT_METADATA, device="cpu")
        result = scorer.score_feature_file(features / "7641519671203630363.pt")
        self.assertEqual(result["checkpoint_sha256"],
                         "5eb7e19792ddbbe02b36b12020696361fefafbe5480c49ce2e9d721d228c7a28")
        self.assertAlmostEqual(result["overall_score"], -1.2253313, places=5)

