import warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,yaml
from pathlib import Path
from eye_tracking_system_tools.analysis.saccade_export import detect_block_saccades
H=Path.home()/'sample_data'
B={'PV_288':(H/'PV_288/2026_06_15/block_011','011'),'PV_143':(H/'PV_143/2025_11_08/block_001','001')}
par=yaml.safe_load(open(Path(__file__).resolve().parents[2]/'configs/analysis_params.yaml'))
def load(an): return detect_block_saccades(B[an][0],an,B[an][1],par)
