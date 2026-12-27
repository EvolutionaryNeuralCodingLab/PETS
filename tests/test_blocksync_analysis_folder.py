"""BlockSync makes a block's analysis/ folder when the block exists and the folder does not.

BlockSync.__init__ needs real Open Ephys files, so these call the check it runs,
_ensure_analysis_folder, on an object with only the two paths it uses.
"""
from eye_tracking_system_tools.preprocessing.BlockSync_class import BlockSync


def _block(block_path):
    bs = BlockSync.__new__(BlockSync)
    bs.block_path = block_path
    bs.analysis_path = block_path / 'analysis'
    return bs


def test_init_runs_the_check():
    import inspect
    src = inspect.getsource(BlockSync.__init__)
    assert src.index("self.analysis_path = self.block_path / 'analysis'") < src.index('self._ensure_analysis_folder()')


def test_missing_analysis_folder_is_created(tmp_path):
    block = tmp_path / 'block_020'
    (block / 'oe_files').mkdir(parents=True)
    _block(block)._ensure_analysis_folder()
    assert (block / 'analysis').is_dir()


def test_existing_analysis_folder_is_left_as_it_is(tmp_path):
    analysis = tmp_path / 'block_020' / 'analysis'
    analysis.mkdir(parents=True)
    (analysis / 'keep.csv').write_text('a\n1\n')
    _block(tmp_path / 'block_020')._ensure_analysis_folder()
    assert [p.name for p in analysis.iterdir()] == ['keep.csv']


def test_no_folder_for_a_block_that_does_not_exist(tmp_path):
    _block(tmp_path / 'block_099')._ensure_analysis_folder()
    assert not (tmp_path / 'block_099').exists()
