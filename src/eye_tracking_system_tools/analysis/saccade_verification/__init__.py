"""Saccade verification: the good/bad marks made in the saccade viewer.

``tags`` reads and writes ``<block>/analysis/saccade_verification/tags.csv``;
``models`` describes a saccade event and its verification state. The saccade
viewer writes these marks and the analysis pipeline reads them, so they live
here, apart from both: no window code is needed to use them.
"""
