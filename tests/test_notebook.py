import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nbformat

from eurosat.config import Config
from eurosat.notebook import Run


BUILDER = Path(__file__).resolve().parents[1] / 'scripts/build_notebook.py'
spec = importlib.util.spec_from_file_location('build_notebook', BUILDER)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class NotebookTests(unittest.TestCase):
    def test_out_of_order_sections_explain_what_to_run(self):
        run = Run(Config(), 'local', '.', '.', 'splits_manifest.json')
        with self.assertRaisesRegex(RuntimeError, 'Section 3'):
            run.run()
        with self.assertRaisesRegex(RuntimeError, 'Section 5'):
            run.show_models()
        with self.assertRaisesRegex(RuntimeError, 'Section 5'):
            run.show_checks()

    def test_summary_counts_the_backbones_and_trained_models(self):
        run = Run(Config(), 'local', '.', '.', 'splits_manifest.json')
        self.assertEqual(run.summary().loc['Backbones', 'value'],
                         '12 = 4 models × 3 baselines; 8 trained here, 4 ImageNet-only')
        config = Config(models=['resnet18', 'vit_b_16'], baselines=['pretrained', 'finetuned'])
        run = Run(config, 'local', '.', '.', 'splits_manifest.json')
        self.assertEqual(run.summary().loc['Backbones', 'value'],
                         '4 = 2 models × 2 baselines; 2 trained here, 2 ImageNet-only')

    def test_rebuild_preserves_settings_and_invalidates_outputs_after_source_changes(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(builder, 'NOTEBOOK', Path(folder) / 'test.ipynb'):
            notebook = builder.build()
            notebook.cells[2].source = notebook.cells[2].source.replace("MODE = 'smoke'", "MODE = 'full'")
            notebook.cells[4].outputs = [nbformat.v4.new_output('stream', text='old output')]
            notebook.cells[4].execution_count = 1
            nbformat.write(notebook, builder.NOTEBOOK)
            rebuilt = builder.build()
            self.assertIn("MODE = 'full'", rebuilt.cells[2].source)
            self.assertTrue(rebuilt.cells[4].outputs)
            with patch.object(builder, 'source_digest', return_value='changed-source'):
                rebuilt = builder.build()
            self.assertEqual(rebuilt.cells[4].outputs, [])
            self.assertIsNone(rebuilt.cells[4].execution_count)

    def test_rebuild_keeps_edited_settings_and_updates_unedited_defaults(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(builder, 'NOTEBOOK', Path(folder) / 'test.ipynb'):
            notebook = builder.build()
            notebook.cells[2].source = notebook.cells[2].source.replace("MODE = 'smoke'", "MODE = 'full'")
            nbformat.write(notebook, builder.NOTEBOOK)
            defaults = builder.settings_cell()
            changed = defaults.replace("'max_zoom': 1.3", "'max_zoom': 1.5")  # A new default in config.py.
            self.assertNotEqual(changed, defaults)
            with patch.object(builder, 'settings_cell', return_value=changed):
                rebuilt = builder.build()
            self.assertIn("'max_zoom': 1.5", rebuilt.cells[2].source)
            self.assertIn("MODE = 'full'", rebuilt.cells[2].source)

    def test_source_digest_ignores_line_endings(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(builder, 'ROOT', Path(folder)):
            module = Path(folder) / 'src/eurosat/module.py'
            module.parent.mkdir(parents=True)
            module.write_bytes(b'x = 1\ny = 2\n')
            linux_checkout = builder.source_digest()
            module.write_bytes(b'x = 1\r\ny = 2\r\n')  # The same file checked out with core.autocrlf=true.
            self.assertEqual(builder.source_digest(), linux_checkout)


if __name__ == '__main__':
    unittest.main()
