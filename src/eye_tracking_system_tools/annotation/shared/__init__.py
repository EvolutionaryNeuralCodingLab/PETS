"""The shared base of the PETS GUIs.

Pieces that more than one GUI uses live here: reading a block, the video
player and its playback, the Open Ephys stream reader, the eye-data file
finder, the annotation file format, the ROI picker and small plot helpers.

The rule (checked by ``tests/test_gui_layers.py``): nothing here imports a
GUI (``preprocessing_gui``, ``block_annotator``, ``event_explorer``,
``analysis.saccade_viewer``), and no GUI imports another GUI.
"""
