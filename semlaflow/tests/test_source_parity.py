"""The model, data, path and scoring code equals the implementation behind the reported results.

File hashes are of the deployed training sources after normalising line endings;
kernel signatures are of the functions used by the final test evaluation.
"""
import unittest

from tests.pinned import SEMLAFLOW, file_sha256, signature

TRAINING_SOURCES = {
    "semlaflow/data/datamodules.py": "65e0477e6cd63dbe22bd813d7d4148e2cc94af1a2bdb2664378878e6d680de0f",
    "semlaflow/data/datasets.py": "8be9bc334a21afdde1e5db28b43c402de33d0b525e64fa459e46c51d2d49ef2b",
    "semlaflow/data/hessian_qm9.py": "1d5ec679759c7fdc0526edf741e1e93642ed100d19aa12f04907ea9119497841",
    "semlaflow/data/interpolate.py": "51ff913762b5cdfefda8a64a8696c12a9fd76a1320cd332bb9a54df60edd7dc8",
    "semlaflow/data/qm9_campaign.py": "6e90e149c9ae6062ded162e0e7a1c1bea1449fd8e6bed252c55a997da44f9fa8",
    "semlaflow/data/qm9_qc.py": "9d240fb9cfb874f9c64f5e68e7c40019c1cc7365c945c6551cf6eb7b41c2ec1b",
    "semlaflow/data/util.py": "ff5fda16db12b615557a988b33b047a16ef5c02dad7fde27823fb035d88a078d",
    "semlaflow/models/fm.py": "e0d318a4f253b0e5ba08fabb4e6310f9787d519bc5aaf5f839545bd49eca8493",
    "semlaflow/models/semla.py": "957443cd392513d1e8f25b8ece07e01ee510e7481f11fabba363536d4ff6ad72",
    "semlaflow/scriptutil.py": "123b646909e26860ae33deb8bc890ea3d5b2fd58fcc80f4c613f97ce4dcc932d",
    "semlaflow/util/functional.py": "41b98fd86494b81f37772338532d6053aa7f9dccbe1efd3b3d98d0927937deb0",
    "semlaflow/util/metrics.py": "b7920afce9ca46a6fe7309b3a90e6bf7ef2c48274ad82a14588bd5672a07f399",
    "semlaflow/util/molrepr.py": "d59dd982638bc5f223a16cbe72822441b686d3f02d1778bffa2aca1992a9d04f",
    "semlaflow/util/rdkit.py": "c482d791613fa28de41efa797ab18c2f3e258248a5385ab5c3fbe62df5799716",
    "semlaflow/util/tokeniser.py": "88f100553a3f8106ac6bfc490b5fab971907fd8091abee3346cf0d5f349b9e76",
}
# Only docstrings differ from the deployed files.
CODE_SIGNATURES = {
    "semlaflow/data/hifm_paths.py": "47ecb6856accc247feb88712400ed5348ee1d0575cc494d9948b1a640e2b131d",
    "semlaflow/data/az_geom.py": "3bed30c0cef592d3f5e30e890ae4a5ac243677be3933b53e9bbccca600ee505b",
}
EVALUATION_KERNELS = {
    "geometry_no_rmsd": "425d83066fa0397ab146006a5385d3c37fbcf9d3f3457e589c57947ef5372519",
    "restore_stats": "cdd75e3b2413491f8c2786c4591aeaa8fed88a4c71ae3f400ead48265ce239d4",
    "reference_records": "fb9ed6af6ada3a9240e11006d81b2165399bf07cfc9a919e84f57268c9bc557d",
    "reference_digest": "f30b1e81b0721530452e7717edf688d9546aceb4b43da60887915a9a5aa768bb",
    "decoded": "a078a4a5f401b2db75f3a239039f64fd5e4afcf5670c63539e245c36240e12c3",
    "accumulate_predictions": "95fd9c94147d3595d428e4c13b67532dd59f332dd4ca98b9c22e2f8275227516",
    "canonical_digest": "044fe4dc2e67306f59a807e97fc64c6fbe8be74010cbfdad1e2326adc86e8330",
    "select_reference_rows": "4e5cadb24b9d30378532368b42dcef2fa824fabc1a967ca99437e4b095c0d664",
    "geom_reference_records": "0630ed5e9617be1b7cdc680935de21afe5579c74b9e49dbc238e6ef6696d3eb4",
    "validate_chunks": "6e73831007a083b04816d77837d4f9c9ce9c355135cf084444de377b3b495d13",
}
MIDI_SHA256 = "2209b29e4b563db2fbf21c9e676f08a91938cdf907addae67556c040f5b145b1"


class SourceParity(unittest.TestCase):
    def test_training_sources_are_unchanged(self):
        for name, expected in TRAINING_SOURCES.items():
            with self.subTest(file=name):
                self.assertEqual(file_sha256(SEMLAFLOW/name), expected)

    def test_path_and_interpolant_code_is_unchanged(self):
        for name, expected in CODE_SIGNATURES.items():
            with self.subTest(file=name):
                self.assertEqual(signature((SEMLAFLOW/name).read_text(encoding="utf-8")), expected)

    def test_evaluation_kernels_are_unchanged(self):
        source = (SEMLAFLOW/"hifm_eval/kernels.py").read_text(encoding="utf-8")
        for name, expected in EVALUATION_KERNELS.items():
            with self.subTest(function=name):
                self.assertEqual(signature(source, name), expected)
        self.assertEqual(file_sha256(SEMLAFLOW/"hifm_eval/midi.py"), MIDI_SHA256)


if __name__ == "__main__":
    unittest.main()
