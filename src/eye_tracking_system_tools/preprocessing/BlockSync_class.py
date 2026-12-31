import h5py
import math
import os
import pathlib
import shutil
from pathlib import Path
import subprocess as sp
import cv2
import numpy as np
import json
# IMPORTANT: Import enum compatibility patch FIRST, before open_ephys.analysis
# This patches enum.StrEnum globally for Python 3.10 compatibility
from . import _enum_compat
import open_ephys.analysis as oea
import pandas as pd
from bokeh.io import output as b_output
from bokeh.models import HoverTool, ColumnDataSource
from bokeh.plotting import figure, show
from bokeh.palettes import Category10
from eye_tracking_system_tools.preprocessing.block_sync_core import list_raw_eye_mp4s
from eye_tracking_system_tools.preprocessing.ellipse_fit import LsqEllipse
from eye_tracking_system_tools.preprocessing.dlc_csv_io import resolve_dlc_csv
from lxml import etree
from tqdm import tqdm
import pickle
from .OERecording import OERecording
from matplotlib import pyplot as plt
from itertools import cycle
import datetime
# Note: bokeh_plotter is imported lazily within methods that use it to avoid circular import
# SciPy is imported on first use: some conda wheels fail to dlopen on Darwin 27+
# (broken PROPACK/COBYLA .so) and a top-level import would block the GUI.


def _scipy_stats():
    import scipy.stats as stats
    return stats


def _scipy_signal():
    from scipy import signal
    return signal


def _fftconvolve(*args, **kwargs):
    from scipy.signal import fftconvolve
    return fftconvolve(*args, **kwargs)


def _scipy_zscore(*args, **kwargs):
    from scipy.stats import zscore
    return zscore(*args, **kwargs)


def _scipy_find_peaks(*args, **kwargs):
    from scipy.signal import find_peaks
    return find_peaks(*args, **kwargs)


'''
This script defines the BlockSync class which takes all of the relevant data for a given trial and can be utilized
to produce a synchronized dataframe for all video sources to be used for further analysis
'''

# noinspection SpellCheckingInspection


class BlockSync:
    """
    This class designed to allow parsing and synchronization of the different files acquired in a given experimental
    block. The class expects a certain file system paradigm:
     - Data will be arranged into block folders under date folders under animal folders,
     where each block contains the next structure:
     Animal_call
          ||
          Date(yyyy_mm_dd) >> block_xxx
                        ||
                Arena_videos -> external arena outputs
                eye_videos -> LE/RE -> video_folder -> video.h264 + .mp4, DLC analysis file.csv, timestamps.csv
                oe_files ->  open ephys output
                analysis -> empty

    """

    def __init__(self, animal_call, experiment_date, block_num, path_to_animal_folder, channeldict=None):
        """
            defines the relevant block for analysis

            Parameters
            ----------
            animal_call :  str
                the name of the animal folder

            experiment_date :  str
                the date of the experiment in yyyy_mm_dd format, if None - will assume no date paradigm

            block_num, :  str
                block number to analyze

            path_to_animal_folder :  str
                path to the folder where animal_call folder is located

            channeldict :  dict
                a dictionary binding the I/O board inputs to specific channel names
                (should ALWAYS correspond with the default naming scheme)


        """
        self.animal_call = animal_call
        self.experiment_date = experiment_date
        self.block_num = block_num
        self.path_to_animal_folder = pathlib.Path(path_to_animal_folder)
        if experiment_date is not None:
            self.block_path = pathlib.Path(
                self.path_to_animal_folder) / self.animal_call / self.experiment_date / ('block_' + self.block_num)
        else:
            self.block_path = pathlib.Path(
                self.path_to_animal_folder) / self.animal_call / ('block_' + self.block_num)
        print(f'instantiated block number {self.block_num} at Path: {self.block_path}, new OE version')
        try:
            dir_to_check = self.block_path / "oe_files"
            self.exp_date_time = os.listdir(dir_to_check)[0]
        except IndexError:
            print(f'block number {self.block_num} does not have open_ephys files')

        # Auto-detect arena_videos layout: support both arena_videos/ and arena_videos/videos/
        # Prefer nested only when it actually contains video files (empty videos/ must not hide flat .avi).
        try:
            from eye_tracking_system_tools.preprocessing.arena_video_io import (
                resolve_arena_path,
            )

            self.arena_path = resolve_arena_path(self.block_path)
        except Exception:
            arena_nested = self.block_path / 'arena_videos' / 'videos'
            arena_flat = self.block_path / 'arena_videos'
            self.arena_path = arena_nested if arena_nested.is_dir() else arena_flat

        self.arena_files = None
        self.arena_videos = None
        self.arena_vidnames = None
        self.arena_timestamps = None
        self.re_videos = None
        self.le_videos = None
        self.le_frame_count = None  # set by handle_eye_videos() for L/R eye line auto-assignment
        self.re_frame_count = None
        self.arena_sync_df = None
        self.anchor_vid_name = None
        self.arena_frame_val_list = None
        self.analysis_path = self.block_path / 'analysis'
        self._ensure_analysis_folder()

        def _resolve_eye_folder(root_path):
            if not root_path.exists():
                return root_path
            subdirs = sorted(
                p for p in root_path.iterdir()
                if p.is_dir() and not p.name.startswith('.')
            )
            return subdirs[0] if subdirs else root_path

        self.l_e_path = _resolve_eye_folder(self.block_path / 'eye_videos' / 'LE')
        if not self.l_e_path.exists():
            print('No left eye videos to work with')
        self.r_e_path = _resolve_eye_folder(self.block_path / 'eye_videos' / 'RE')
        if not self.r_e_path.exists():
            print('No right eye videos to work with')
        if (self.analysis_path / 'arena_brightness.csv').exists():
            self.arena_brightness_df = pd.read_csv(self.analysis_path / 'arena_brightness.csv')
            if 'Unnamed: 0' in self.arena_brightness_df.columns:
                self.arena_brightness_df = self.arena_brightness_df.drop(axis=1, labels='Unnamed: 0')
        else:
            self.arena_brightness_df = None
        if channeldict is None:
            self.channeldict = {
                4: 'LED_driver',
                5: 'L_eye_TTL',
                1: 'Arena_TTL',
                7: 'Logical ON/OFF',
                8: 'R_eye_TTL'
            }
        else:
            self.channeldict = channeldict
        p = self.block_path / 'oe_files'
        dirname = os.listdir(p)
        try:
            self.oe_dirname = [i for i in dirname if (p / i).is_dir()][0]
            p = self.block_path / 'oe_files' / self.oe_dirname
            dirname = os.listdir(p)
        except IndexError:
            print('No open ephys files here!!!!')
        try:
            rec_node_dirs = [i for i in dirname if (p / i).is_dir()]
            if rec_node_dirs:
                # OE 0.6.x: nested Record Node folder (e.g. experiment_1_recording_0/Record Node 101/)
                self.rec_node_dirname = rec_node_dirs[0]
                self.oe_path = self.block_path / 'oe_files' / self.oe_dirname / self.rec_node_dirname
            else:
                # OE 0.5.x (legacy): flat structure - experiment folder IS the recording folder
                self.rec_node_dirname = None
                self.oe_path = self.block_path / 'oe_files' / self.oe_dirname
            self.settings_xml = self.oe_path / 'settings.xml'
            self.sample_rate = self.get_sample_rate()
            # Try standalone mode first (use directory), fall back to legacy mode if metadata file exists
            oe_metadata_file_path = [i for i in self.oe_path.iterdir() if 'OE_metaData' in str(i)]
            if len(oe_metadata_file_path) > 0 and oe_metadata_file_path[0].is_file():
                self.oe_metadata_file_path = oe_metadata_file_path[0]
                # Use standalone mode (directory) instead of legacy mode (metadata file)
                self.oe_rec = OERecording(self.oe_path)
                print('created the .oe_rec attribute as an open ephys recording obj with get_data functionality (standalone mode)')
            else:
                # No metadata file found, use standalone mode directly
                self.oe_rec = OERecording(self.oe_path)
                print('created the .oe_rec attribute as an open ephys recording obj with get_data functionality (standalone mode, no metadata file)')
        except (IndexError, FileNotFoundError):
            print('No open ephys record node here!!!')
        self.oe_events = None
        self.block_starts = None
        self.block_ends = None
        self.block_length = None
        self.blocksync_df = None
        self.synced_videos = None
        self.accuracy_report = None
        self.anchor_signal = None
        self.le_frame_val_list = None
        self.re_frame_val_list = None
        self.eye_brightness_df = None
        self.l_eye_values = None
        self.r_eye_values = None
        self.arena_vid_first_t = None
        self.arena_vid_last_t = None
        self.r_vid_first_t = None
        self.r_vid_last_t = None
        self.l_vid_first_t = None
        self.l_vid_last_t = None
        self.synced_videos_validated = None
        self.le_csv = None
        self.re_csv = None
        self.le_dlc_path = None
        self.re_dlc_path = None
        self.dlc_ellipse_fit_report = None
        self.le_ellipses = None
        self.re_ellipses = None
        self.euclidean_speed_per_frame = None
        self.movement_df = None
        self.no_movement_frames = None
        self.saccade_dict = None
        self.eye_diff_list = None
        self.le_df = None
        self.re_df = None
        self.lag_direction = None
        self.l_e_speed = None
        self.r_e_speed = None
        self.ms_axis = None
        self.r_saccades = None
        self.l_saccades = None
        self.manual_sync_df = None
        self.final_sync_df = None
        self.r_saccades_chunked = None
        self.l_saccades_chunked = None
        self.L_pix_size = None
        self.R_pix_size = None
        self.L_focal_length = None
        self.R_focal_length = None
        self.eye_diff_mode = None
        self.zeroth_sample_number = None
        self.get_zeroth_sample_number()
        self.saccade_dict = None
        self.synced_saccades_dict = None
        self.non_synced_saccades_dict = None
        self.non_synced_saccades_df = None
        self.synced_saccades_df = None
        self.led_blink_frames_l = None
        self.led_blink_frames_r = None
        self.le_jitter_dict = None
        self.re_jitter_dict = None
        self.left_rotation_matrix = None
        self.left_rotation_angle = None
        self.right_rotation_matrix = None
        self.right_rotation_angle = None
        self.right_eye_data = None
        self.left_eye_data = None
        self.liz_mov_df = None

    def __str__(self):
        return str(f'{self.animal_call}, block {self.block_num}, on {self.exp_date_time}')

    def __repr__(self):
        return str(
            f'BlockSync object for animal {self.animal_call} with \n'
            f'block_num {self.block_num} at date {self.exp_date_time}')

    # ============================================================================
    # INITIALIZATION AND SETUP
    # ============================================================================

    def _ensure_analysis_folder(self):
        """Make block/analysis when the block exists and has none: every step writes there,
        and a block made by hand or by an older organizer may lack it."""
        if self.block_path.is_dir() and not self.analysis_path.exists():
            self.analysis_path.mkdir()
            print(f'created {self.analysis_path}')

    def get_sample_rate(self):
        """
        This is a utility function that gets the sample rate for the block through the settings.xml file under the
        EDITOR branch of the xml
        :return:
        """
        sample_rate = None
        try:
            xml_tree = etree.parse(str(self.settings_xml))
            xml_root = xml_tree.getroot()
            for child in xml_root.iter():
                if child.tag == 'EDITOR':
                    try:
                        sample_rate = int(float(child.attrib['SampleRateString'][:4]) * 1000)
                    except KeyError:
                        continue
            if sample_rate is not None:
                print(f'Found the sample rate for block {self.block_num} in the xml file, it is {sample_rate} Hz')
            else:
                print(f'could not find the sample rate for block_{self.block_num} in the xml file, '
                      f'looking for it in the first recording...')
                sample_rate = self.get_sample_rate_cont()
        except OSError:
            print('could not find the sample rate in the xml file due to error, will '
                  'look in the cont file of the first recording...')
            sample_rate = self.get_sample_rate_cont()

        finally:
            if sample_rate is not None:
                return sample_rate
            else:
                print('faild to find the sample, rate - please enter it manually')
                sample_rate = input('sample_rate = ?')
                return sample_rate

    def get_sample_rate_cont(self):
        """
        This is a function that determines the sample rate of a block via the first .continuous file in the oe_folder
        :return: sample rate if found one
        """
        file_name = sorted([i for i in os.listdir(self.oe_path) if '.continuous' in i])[0]
        file_path = self.oe_path / file_name
        f = open(file_path, 'rb')
        b = f.readlines(1024)
        sample_rate = None
        for i in b:
            if 'sampleRate' in str(i):
                # print(str(i)[9])
                start_position = str(i).find('=') + 2
                sample_rate = int((str(i)[start_position:-4]))
        f.close()
        if sample_rate is not None:
            print(f'found the sample rate, it is {sample_rate}')
            return sample_rate
        else:
            print('could not find the sample rate')
            return None

    # ============================================================================
    # CORE DATA PREPARATION PIPELINE
    # ============================================================================
    # [USED IN SYNC PIPELINE] These methods are called in the synchronization workflow

    def oe_events_to_csv(self, align_to_zero=True):
        """
        This method takes the open ephys events and puts them in a csv file, if align ot zero is true will align first
        acquired sample with sample # 0 (the native OpenEphys timestamps are aligned to oe clock 0, which is almost
        always prior to acquisition start)

        """

        # helper functions:
        def subtract_number_from_column(df, subtraction_number, column_names):
            """
            This function deals with aligning open-ephys events such
            that sample #0t is given to the first aquired sample
            """
            # Create a copy of the DataFrame to avoid modifying the original
            sub_df = df.copy()

            # Iterate over the column names in the list
            for column_name in column_names:
                # Check if the column exists in the DataFrame
                if column_name in sub_df.columns:
                    # Get the indices where the column value is not NaN
                    indices = sub_df.index[~pd.isna(sub_df[column_name])]

                    # Subtract the subtraction number from the selected indices
                    sub_df.loc[indices, column_name] -= subtraction_number

            return sub_df

        csv_export_path = self.block_path / 'oe_files' / self.oe_dirname / 'events.csv'
        csv_export_path.parent.mkdir(parents=True, exist_ok=True)
        if not csv_export_path.is_file():
            try:
                # Try open_ephys.analysis (OE 0.6.x format)
                session = oea.Session(str(self.oe_path.parent))
                events_df = session.recordnodes[0].recordings[0].events
                if align_to_zero:
                    print(f'aligning to zero with {self.zeroth_sample_number}')
                    subtracted_df = subtract_number_from_column(events_df,
                                                                int(self.zeroth_sample_number),
                                                                ['sample_number'])
                    subtracted_df.to_csv(csv_export_path)
                    print(f'open ephys events aligned to zero & exported to csv file at {csv_export_path}')
                else:
                    events_df.to_csv(csv_export_path)
                    print(f'open ephys events exported to csv file at {csv_export_path}')
            except Exception:
                # Fallback: use standalone binary .events reader (OE 0.5.x and 0.6.x)
                print('open_ephys.analysis failed, using standalone binary .events reader')
                zeroth = int(self.zeroth_sample_number) if self.zeroth_sample_number is not None else None
                events_df = self.oe_rec.read_events_to_dataframe(
                    align_to_zero=align_to_zero,
                    zeroth_sample=zeroth
                )
                events_df.to_csv(csv_export_path)
                print(f'open ephys events (standalone) exported to csv file at {csv_export_path}')
        else:
            print('events.csv file already exists')

    def handle_arena_files(self, *, convert_non_mp4: bool = False):
        """
        Method to fix arena file names and append them to separate video and timestamp lists.
        This is a preliminary stage for arena internal synchronization.

        Parameters
        ----------
        convert_non_mp4 : bool
            When True and no ``.mp4`` files are present, convert convertible formats
            (e.g. ``.avi``) to ``.mp4`` via ffmpeg. When False, raises
            ``ArenaVideosNeedConversion`` if only convertible files exist.

        sets the following attributes:
        self.arena_videos: list
            list of videos after name correction
        self.arena_timestamps : list
            list of .csv files associated with
        """
        from eye_tracking_system_tools.preprocessing.arena_video_io import (
            ArenaVideosNeedConversion,
            convert_arena_videos_to_mp4,
            list_convertible_arena_videos,
            resolve_arena_path,
        )

        print('handling arena files')
        self.arena_path = resolve_arena_path(self.block_path)
        if not self.arena_path.is_dir():
            self.arena_files = []
            self.arena_videos = []
            self.arena_timestamps = []
            self.arena_vidnames = []
            raise FileNotFoundError(
                f"Arena videos folder not found under {self.block_path / 'arena_videos'}"
            )

        self.arena_files = [x for x in self.arena_path.iterdir()]
        # fix names
        for i in list(self.arena_files):
            if i.is_file() and '-' in i.name:
                newname = i.name.replace('-', '_')
                newpath = i.parent / newname
                try:
                    i.replace(newpath)
                except OSError as e:
                    print(f'could not rename {i.name}: {e}')
        self.arena_files = [x for x in self.arena_path.iterdir()]
        self.arena_videos = [
            x for x in self.arena_files if x.is_file() and x.suffix.lower() == '.mp4'
        ]
        self.arena_timestamps = [
            x for x in self.arena_files if x.is_file() and x.suffix.lower() == '.csv'
        ]
        if len(self.arena_timestamps) == 0:
            try:
                self.arena_timestamps = \
                    [x for x in [y for y in (self.arena_path / 'frames_timestamps').iterdir()] if x.suffix == '.csv']
            except FileNotFoundError:
                print('no arena timestamps folder found')

        if len(self.arena_videos) == 0:
            convertible = list_convertible_arena_videos(self.arena_path)
            if convertible and convert_non_mp4:
                print(
                    f'No .mp4 arena videos; converting {len(convertible)} file(s) with ffmpeg...'
                )
                convert_arena_videos_to_mp4(self.arena_path)
                self.arena_files = [x for x in self.arena_path.iterdir()]
                self.arena_videos = [
                    x
                    for x in self.arena_files
                    if x.is_file() and x.suffix.lower() == '.mp4'
                ]
            elif convertible:
                raise ArenaVideosNeedConversion(convertible, self.arena_path)
            else:
                raise RuntimeError(
                    f"No .mp4 arena videos found in {self.arena_path}. "
                    "Place arena .mp4 files there, or provide a convertible format "
                    f"({', '.join(sorted({'.avi', '.mov', '.mkv'}))} …)."
                )

        if len(self.arena_videos) == 0:
            raise RuntimeError(
                f"Arena video conversion produced no .mp4 files under {self.arena_path}."
            )

        self.arena_vidnames = [i.name for i in self.arena_videos]
        print(f'Arena video Names:')
        print(*self.arena_vidnames, sep='\n')

    def handle_eye_videos(self):
        """
        Convert and rename eye tracking .h264 videos into .mp4 and set video lists.

        Requires MP4Box on PATH (from GPAC: on Ubuntu/Debian install with
        ``sudo apt install gpac``; on Windows install GPAC and add it to PATH).
        """
        print('handling eye video files')
        eye_vid_path = self.block_path / 'eye_videos'
        print('converting videos...')
        files_to_convert = [
            str(file) for file in eye_vid_path.rglob('*.h264') if 'DLC' not in str(file)
        ]
        converted_files = [str(file) for file in eye_vid_path.rglob('*.mp4') if 'DLC' not in str(file)]
        converted_set = set(converted_files)
        # Only need conversion when .h264 exists and corresponding .mp4 does not (e.g. converted on another machine)
        def _needs_conversion(h264_path):
            base = h264_path[:-5]  # strip '.h264'
            return (base + '.mp4') not in converted_set and (base + '_LE.mp4') not in converted_set
        files_that_need_conversion = [f for f in files_to_convert if _needs_conversion(f)]
        print(f'h264 files found: {len(files_to_convert)}; already have .mp4 (skip): {len(files_to_convert) - len(files_that_need_conversion)}; to convert: {len(files_that_need_conversion)}')
        if len(files_that_need_conversion) == 0:
            print('no eye videos to convert (all .mp4 present or no .h264); continuing to validate and set video lists.')
        else:
            # MP4Box must be on PATH (e.g. from gpac: apt install gpac on Ubuntu)
            mp4box = shutil.which('MP4Box')
            if not mp4box:
                raise FileNotFoundError(
                    "MP4Box not found on PATH. Install GPAC: on Ubuntu/Debian run "
                    "sudo apt install gpac; on Windows install GPAC and add it to PATH."
                )
            for file in files_that_need_conversion:
                fps = file[file.find('hz') - 2:file.find('hz')]
                if len(fps) != 2:
                    fps = 60
                    print('could not determine fps, using 60...')
                out_mp4 = f'{file[:-5]}.mp4'
                sp.run([mp4box, '-fps', str(fps), '-add', file, out_mp4], check=True)
                print(fr'{file} converted ')
        print('Validating videos...')
        videos_to_inspect = \
            [str(file) for file in eye_vid_path.rglob('*.mp4') if 'DLC' not in str(file)]
        timestamps_to_inspect = \
            [str(file) for file in eye_vid_path.rglob('*.csv') if 'timestamps.csv' in str(file)]
        if len(videos_to_inspect) == len(timestamps_to_inspect):
            for vid in range(len(videos_to_inspect)):
                timestamps = pd.read_csv(timestamps_to_inspect[vid])
                num_reported = timestamps.shape[0]
                cap = cv2.VideoCapture(videos_to_inspect[vid])
                length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                print(f'The video named {os.path.split(videos_to_inspect[vid])[1]} has reported {num_reported} frames '
                      f'and has {length} frames, it has dropped {num_reported - length} frames')
                cap.release()
        else:
            print(f'something wrong with the inspection, numbers of files does not match:')
            print(f'videos_to_inspect = {videos_to_inspect}')
            print(f'timestamps_to_inspect = {timestamps_to_inspect}')

        stamp = 'LE'
        path_to_stamp = eye_vid_path / stamp
        videos_to_stamp = [str(p) for p in path_to_stamp.rglob('*.mp4')]
        for vid in videos_to_stamp:
            if stamp + '.mp4' not in str(vid):
                print('stamping LE video')
                try:
                    os.rename(vid, fr'{vid[:-4]}_{stamp}{vid[-4:]}')
                except FileExistsError as e:
                    print('could not re-stamp the video because the label is already there')

        # Use pathlib so LE/RE lists and frame counts work on both Windows and Linux
        le_dir = self.block_path / 'eye_videos' / 'LE'
        re_dir = self.block_path / 'eye_videos' / 'RE'
        self.le_videos = [str(p) for p in le_dir.rglob('*.mp4') if 'DLC' not in str(p)]
        self.re_videos = [str(p) for p in re_dir.rglob('*.mp4') if 'DLC' not in str(p)]
        # Store frame counts for manual line mapping (L_eye_TTL / R_eye_TTL auto-assignment)
        if self.le_videos:
            cap_le = cv2.VideoCapture(str(self.le_videos[0]))
            n = int(cap_le.get(cv2.CAP_PROP_FRAME_COUNT))
            cap_le.release()
            if n > 0:
                self.le_frame_count = n
        if self.re_videos:
            cap_re = cv2.VideoCapture(str(self.re_videos[0]))
            n = int(cap_re.get(cv2.CAP_PROP_FRAME_COUNT))
            cap_re.release()
            if n > 0:
                self.re_frame_count = n

    @staticmethod
    def get_roi_auto_brightest_2x2(vid_path, threshold_value=30):
        """
        Choose a 2x2 pixel ROI at the brightest spot of the first frame (after threshold).
        Used for automatic brightness extraction when manual ROI selection is not desired.

        Parameters
        ----------
        vid_path : str or Path
            Path to the eye video.
        threshold_value : float
            Threshold applied before finding brightest 2x2 (same as in produce_frame_val_list_with_roi).

        Returns
        -------
        tuple or None
            ROI (x, y, 2, 2) for use with produce_frame_val_list_with_roi, or None if the frame
            cannot be read or is too small.
        """
        cap = cv2.VideoCapture(str(vid_path))
        if not cap.isOpened():
            return None
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_TOZERO)
        h, w = thresh.shape
        if h < 2 or w < 2:
            return None
        kernel = np.ones((2, 2), dtype=np.float32)
        sums = cv2.filter2D(thresh.astype(np.float32), -1, kernel)
        valid = sums[0 : h - 1, 0 : w - 1]
        yi, xi = np.unravel_index(np.argmax(valid), valid.shape)
        return (int(xi), int(yi), 2, 2)

    @staticmethod
    def produce_frame_val_list_with_roi(vid_path, roi, threshold_value):
        """
        Calculate mean pixel values within a user-defined ROI for each frame.

        Parameters
        ----------
        vid_path: str
            Path to the video for analysis

        roi: tuple
            User-defined ROI for the video

        threshold_value: float
            The threshold to use in order to concentrate on LEDs

        Returns
        -------
        frame_val_list: list
            A list of mean pixel values for each frame after threshold
        """
        print(f'Working on video {vid_path}')
        cap = cv2.VideoCapture(vid_path)

        if not cap.isOpened():
            print(f"Error: Cannot open video {vid_path}")
            return []

        frame_val_list = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        for _ in tqdm(range(total_frames), desc=f'Processing {vid_path}', unit='frame'):
            ret, frame = cap.read()
            if not ret:
                break

            # Crop frame to ROI
            x, y, w, h = map(int, roi)
            cropped_frame = frame[y:y + h, x:x + w]

            # Convert to grayscale and apply threshold
            gray_frame = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2GRAY)
            _, thresh_frame = cv2.threshold(gray_frame, threshold_value, 255, cv2.THRESH_TOZERO)

            # Calculate mean brightness
            mean_val = np.mean(thresh_frame)
            frame_val_list.append(mean_val)

        cap.release()
        print(f'Finished video {vid_path}, processed {len(frame_val_list)} frames')
        return frame_val_list

    def get_eye_brightness_vectors(self, threshold_value=30, export=True, use_auto_roi=True, create_if_missing=False):
        """
        This is a utility function that generates the eye brightness vectors for later synchronization.
        This step should be performed by a long looper over all data before synchronization.

        Parameters
        ----------
        threshold_value: float
            The threshold value to use as mask before calculating brightness
        export: bool
            If True, will export the vectors into two .csv files
        use_auto_roi: bool
            If True, try to use a 2x2 ROI at the brightest spot of the first frame for each eye.
            If auto ROI fails for any eye (or is not desired), falls back to manual ROI selection.
        create_if_missing: bool
            If True and the brightness pkl does not exist, create it without prompting (for scripts).
            If False, prompt the user when the file is missing.

        Returns
        -------
        None
        """
        print(f'Getting eye brightness values for block {self.block_num}...')

        if self.le_videos is None:
            self.le_videos = list_raw_eye_mp4s(self.block_path, "left")
        if self.re_videos is None:
            self.re_videos = list_raw_eye_mp4s(self.block_path, "right")

        p = self.analysis_path / 'eye_brightness_values_dict.pkl'
        if p.is_file():
            print('Found an existing file!')
            with open(p, 'rb') as file:
                eye_brightness_dict = pickle.load(file)
                self.le_frame_val_list = eye_brightness_dict.get('left_eye', None)
                self.re_frame_val_list = eye_brightness_dict.get('right_eye', None)
        else:
            if not create_if_missing:
                answer = input('No eye brightness file exists. Want to create it? (no / any other answer): ')
                if answer.lower() == 'no':
                    return
            else:
                print('No eye brightness file exists. Creating with auto ROI.')

            rois = {}
            if use_auto_roi:
                roi_le = self.get_roi_auto_brightest_2x2(self.le_videos[0], threshold_value)
                roi_re = self.get_roi_auto_brightest_2x2(self.re_videos[0], threshold_value)
                if roi_le is not None and roi_re is not None:
                    rois['Left Eye'] = roi_le
                    rois['Right Eye'] = roi_re
                    print('Using automatic 2x2 ROI at brightest spot for both eyes.')
                else:
                    if roi_le is None:
                        print('Auto ROI failed for left eye, falling back to manual selection.')
                    if roi_re is None:
                        print('Auto ROI failed for right eye, falling back to manual selection.')
                    rois = {}

            if not rois:
                if create_if_missing:
                    raise RuntimeError(
                        "Auto ROI failed for at least one eye and create_if_missing=True; "
                        "cannot prompt for manual ROI. Create brightness manually or set use_auto_roi=False."
                    )
                # Manual ROI selection
                for eye, vid in zip(['Left Eye', 'Right Eye'], [self.le_videos[0], self.re_videos[0]]):
                    cap = cv2.VideoCapture(vid)
                    if not cap.isOpened():
                        print(f"Error: Cannot open video {vid}")
                        continue

                    ret, frame = cap.read()
                    if not ret:
                        print(f"Error: Cannot read the first frame of {vid}")
                        cap.release()
                        continue

                    roi = cv2.selectROI(f"Select ROI for {eye}", frame, showCrosshair=True, fromCenter=False)
                    rois[eye] = roi
                    cv2.destroyWindow(f"Select ROI for {eye}")
                    cap.release()

            # Calculate brightness vectors
            self.le_frame_val_list = self.produce_frame_val_list_with_roi(self.le_videos[0], rois['Left Eye'],
                                                                          threshold_value)
            self.re_frame_val_list = self.produce_frame_val_list_with_roi(self.re_videos[0], rois['Right Eye'],
                                                                          threshold_value)

            if export:
                export_path = p
                frame_val_dict = {
                    'left_eye': self.le_frame_val_list,
                    'right_eye': self.re_frame_val_list
                }
                with open(export_path, 'wb') as file:
                    pickle.dump(frame_val_dict, file)

        print("Eye brightness vectors generation complete.")

    def load_eye_brightness_vectors(self, threshold_value=30, export=True):
        """
        This is a utility function that generates the eye brightness vectors for later synchronization
        This step should be performed by a long looper over all data before synchronization
        :param threshold_value: The threshold value to use as mask before claculating brightness
        :param export: if true will export the vectors into two .csv files
        :return: /
        """
        with open(self.analysis_path / 'eye_brightness_values_dict.pkl', 'rb') as file:
            eye_brightness_dict = pickle.load(file)

        if self.le_videos is None:
            self.le_videos = list_raw_eye_mp4s(self.block_path, "left")
        if self.re_videos is None:
            self.re_videos = list_raw_eye_mp4s(self.block_path, "right")
        if self.le_frame_val_list is None:
            self.le_frame_val_list = eye_brightness_dict['left_eye']
        if self.re_frame_val_list is None:
            self.re_frame_val_list = eye_brightness_dict['right_eye']

        if export:
            export_path = self.analysis_path / 'eye_brightness_values_dict.pkl'
            frame_val_dict = {

                'left_eye': self.le_frame_val_list,
                'right_eye': self.re_frame_val_list
            }

            with open(export_path, 'wb') as file:
                pickle.dump(frame_val_dict, file)

    def oe_events_parser(
        self,
        open_ephys_csv_path,
        channel_names,
        arena_channel_name: str = "Arena_TTL",
        export_path=None,
        auto_break_selection: bool = False,
        # --- NEW (optional overrides) ---
        manual_line_map: dict | None = None,   # e.g. {"Arena_TTL": 3, "L_eye_TTL": 1, "R_eye_TTL": 2}
        arena_window: dict | None = None,      # {"arena_start_timestamp": int, "arena_end_timestamp": int, "arena_start_index": int}
        gap_threshold_ms: float = 1000.0):      # used by the original "break" paradigm
        
        """
        Parse Open Ephys events.csv (exported from Open Ephys Analysis Tools).

        Parameters
        ----------
        open_ephys_csv_path : str | Path
            Path to events.csv
        channel_names : dict
            Mapping {line_int: "role_name"} (your original channeldict style)
        arena_channel_name : str
            Role name used as the anchor TTL stream (default "Arena_TTL")
        export_path : str | Path | None
            If provided, save parsed_events.csv here
        auto_break_selection : bool
            Original behavior: auto-select break indices if >2 breaks exist
        manual_line_map : dict | None
            Optional mapping {"RoleName": line_int}. If provided, overrides channel_names.
        arena_window : dict | None
            Optional explicit arena window. If provided, overrides break-detection logic for arena.
            Keys: arena_start_timestamp, arena_end_timestamp, arena_start_index
        gap_threshold_ms : float
            Threshold for detecting breaks in arena TTL stream (original paradigm)

        Returns
        -------
        open_ephys_events : pd.DataFrame
        arena_start_timestamp : int
        arena_end_timestamp : int
        """

        # --- read source ---
        df = pd.read_csv(open_ephys_csv_path)
        # Ensure expected columns exist (line, state, sample_number)
        for col in ("line", "state", "sample_number"):
            if col not in df.columns:
                raise ValueError(
                    f"events.csv must have columns 'line', 'state', 'sample_number'. Found: {list(df.columns)}"
                )
        channels = np.unique(df["line"].to_numpy(copy=True))
        df_onstate = df[df["state"] == 1]  # rising edges only

        # --- if user provided role->line map, convert to the expected line->role dict ---
        if manual_line_map is not None:
            channel_names = {int(v): str(k) for k, v in manual_line_map.items()}
        elif channel_names is None or not channel_names:
            # No channel mapping: use line numbers as role names (e.g. line_1, line_2)
            channel_names = {int(c): f"line_{int(c)}" for c in channels}

        ls = []

        # Will be set when arena channel is processed
        arena_start_stop = None
        arena_start_timestamp = None
        arena_end_timestamp = None

        # Iterate over channel_names to ensure every mapped role (including L_eye_TTL, R_eye_TTL)
        # is processed. Use line numbers from the mapping so we don't miss roles due to
        # iteration order or type mismatches between events.csv "line" and our keys.
        for chan_int, sname in channel_names.items():
            # Match line (events.csv "line" may be int or float)
            line_vals = pd.to_numeric(df_onstate["line"], errors="coerce")
            mask = line_vals == chan_int
            s = df_onstate.loc[mask, "sample_number"].copy()
            s.name = sname

            if len(s) == 0 and sname in ("L_eye_TTL", "R_eye_TTL"):
                raise ValueError(
                    f"No rising-edge events found for {sname} (line {chan_int}) in events.csv. "
                    "Check that the line numbers match the data."
                )

            # Arena handling
            if sname == arena_channel_name:
                if len(s) < 2:
                    raise ValueError(
                        f"Arena channel '{arena_channel_name}' (line {chan_int}) has <2 rising edges; cannot define window."
                    )

                if arena_window is not None:
                    # --- MANUAL OVERRIDE PATH ---
                    arena_start_timestamp = int(arena_window["arena_start_timestamp"])
                    arena_end_timestamp = int(arena_window["arena_end_timestamp"])
                    arena_start_index = int(arena_window["arena_start_index"])

                    # sanity: clamp index into [0, len(s)-1]
                    if arena_start_index < 0 or arena_start_index >= len(s):
                        raise ValueError(
                            f"arena_start_index={arena_start_index} out of range for arena TTL length={len(s)}."
                        )

                    # arena_start_stop is used later only for frame-zero alignment; mimic the original structure
                    # The numbering below starts one after this entry (the last signal before the start).
                    arena_start_stop = np.array([arena_start_index - 1], dtype=int)

                    print(f"[manual] arena first frame timestamp: {arena_start_timestamp}")
                    print(f"[manual] arena end frame timestamp: {arena_end_timestamp}")

                else:
                    # --- ORIGINAL AUTO "BREAK" PARADIGM ---
                    diff_arr_ms = np.diff(s.values) / (self.sample_rate / 1000.0)  # ms
                    arena_start_stop = np.where(diff_arr_ms > gap_threshold_ms)[0]
                    option_count = len(arena_start_stop)

                    if option_count > 2:
                        if auto_break_selection:
                            # max-diff logic (your original approach)
                            ind_max_diff = int(np.argmax(np.diff(arena_start_stop)))
                            start_ind = int(arena_start_stop[ind_max_diff])
                            end_ind = int(arena_start_stop[ind_max_diff + 1])
                        else:
                            # interactive (ensure int conversion)
                            start_choice_ind = int(
                                input(
                                    f"There should be 2 breaks in arena TTLs but found {option_count}.\n"
                                    f"Break indices: {arena_start_stop.tolist()}\n"
                                    f"Choose WHICH break (0..{option_count-1}) to use as START: "
                                )
                            )
                            end_choice_ind = int(
                                input(f"Choose WHICH break (0..{option_count-1}) to use as END: ")
                            )
                            start_ind = int(arena_start_stop[start_choice_ind])
                            end_ind = int(arena_start_stop[end_choice_ind])

                        arena_start_timestamp = int(s.iloc[start_ind + 1])
                        arena_end_timestamp = int(s.iloc[end_ind])
                        print(f"arena first frame timestamp: {arena_start_timestamp}")
                        print(f"arena end frame timestamp: {arena_end_timestamp}")

                    elif option_count == 2:
                        print(f"the arena TTLs are signaling start and stop positions at {arena_start_stop}")
                        arena_start_timestamp = int(s.iloc[int(arena_start_stop[0]) + 1])
                        arena_end_timestamp = int(s.iloc[int(arena_start_stop[1])])
                        print(f"arena first frame timestamp: {arena_start_timestamp}")
                        print(f"arena end frame timestamp: {arena_end_timestamp}")

                    else:
                        # IMPORTANT: fail loudly so the wrapper can catch and launch manual mode
                        raise ValueError(
                            f"Could not infer arena start/stop from breaks: found {option_count} gaps > {gap_threshold_ms} ms "
                            f"for arena_channel_name='{arena_channel_name}' (line {chan_int})."
                        )

            # Counter per channel (rising edge count)
            s_counter = pd.Series(
                data=np.arange(len(s), dtype="int32"),
                index=s.index.values,
                name=sname + "_frame"
            )

            ls.append(s)
            ls.append(s_counter)

        if len(ls) == 0:
            raise ValueError(
                "No TTL channels were parsed (no overlap between events.csv 'line' values and channel_names mapping)."
            )

        open_ephys_events = pd.concat(ls, axis=1)

        # Ensure L_eye_TTL and R_eye_TTL exist when in mapping (required for downstream sync)
        for req_col in ("L_eye_TTL", "R_eye_TTL"):
            if req_col in channel_names.values() and req_col not in open_ephys_events.columns:
                raise ValueError(
                    f"parsed_events is missing required column '{req_col}'. "
                    f"channel_names={channel_names}. Columns: {list(open_ephys_events.columns)}"
                )
            if req_col in channel_names.values() and f"{req_col}_frame" not in open_ephys_events.columns:
                raise ValueError(f"parsed_events is missing required column '{req_col}_frame'.")

        # Ensure arena was found/parsed
        if arena_start_stop is None or len(arena_start_stop) == 0 or arena_start_timestamp is None or arena_end_timestamp is None:
            raise ValueError(
                f"Arena channel '{arena_channel_name}' could not be parsed into a valid window. "
                f"Provide manual_line_map and arena_window."
            )

        # Align arena frames to start at 0 (original behavior)
        open_ephys_events[f"{arena_channel_name}_frame"] = (
            open_ephys_events[f"{arena_channel_name}_frame"] - (int(arena_start_stop[0]) + 1)
        )

        # Remove pre-start and post-end arena frames
        open_ephys_events.loc[open_ephys_events[f"{arena_channel_name}_frame"] < 0, f"{arena_channel_name}_frame"] = np.nan
        open_ephys_events.loc[open_ephys_events[arena_channel_name] > arena_end_timestamp, f"{arena_channel_name}_frame"] = np.nan

        # Extract falling edges for LED_driver if it exists in channel_names
        led_driver_line = None
        for line, name in channel_names.items():
            if name == 'LED_driver':
                led_driver_line = line
                break
        
        if led_driver_line is not None:
            # Extract falling edges (state == 0) for LED_driver
            df_offstate = df[df["state"] == 0]  # falling edges
            led_falling_samples = df_offstate["sample_number"][df_offstate["line"] == led_driver_line].values
            if len(led_falling_samples) > 0:
                # Create a Series with indices offset to avoid overlap with existing data
                # Use a large offset (e.g., 1000000) so indices don't conflict
                # dropna() will still extract the values correctly
                offset = 1000000
                led_falling = pd.Series(
                    led_falling_samples,
                    index=range(offset, offset + len(led_falling_samples)),
                    name="LED_driver_fall"
                )
                # Concatenate - pandas will align indices, NaN where indices don't match
                # dropna() will extract the actual falling edge values
                open_ephys_events = pd.concat([open_ephys_events, led_falling], axis=1)
                # Verify the column was added and has values
                if 'LED_driver_fall' in open_ephys_events.columns:
                    n_falling = open_ephys_events['LED_driver_fall'].dropna().shape[0]
                    print(f"Added {len(led_falling_samples)} falling edges for LED_driver (verified: {n_falling} non-NaN values in column)")
                else:
                    print(f"Warning: LED_driver_fall column not found after concatenation")

        # Export
        if export_path is not None:
            open_ephys_events.to_csv(export_path)

        return open_ephys_events, arena_start_timestamp, arena_end_timestamp


    def _summarize_ttl_lines_from_events_csv(self, events_csv_path: Path) -> pd.DataFrame:
        df = pd.read_csv(events_csv_path)
        if "line" not in df.columns or "state" not in df.columns or "sample_number" not in df.columns:
            raise ValueError(
                f"events.csv must have columns 'line', 'state', 'sample_number'. Found: {list(df.columns)}"
            )
        df_on = df[df["state"] == 1].copy()

        out = []
        for line, g in df_on.groupby("line"):
            s = g["sample_number"].to_numpy(dtype=np.int64)
            s.sort()
            n = len(s)
            if n < 5:
                out.append(dict(line=int(line), n_rising=n, est_hz=np.nan, median_dt_ms=np.nan,
                                t_first_s=float(s[0]/self.sample_rate) if n else np.nan,
                                t_last_s=float(s[-1]/self.sample_rate) if n else np.nan))
                continue
            dt = np.diff(s)
            med_dt_ms = float(np.median(dt) / (self.sample_rate / 1000.0))
            est_hz = float(self.sample_rate / np.median(dt))
            out.append(dict(
                line=int(line),
                n_rising=n,
                est_hz=est_hz,
                median_dt_ms=med_dt_ms,
                t_first_s=float(s[0] / self.sample_rate),
                t_last_s=float(s[-1] / self.sample_rate),
            ))

        if not out:
            return pd.DataFrame(columns=["line", "n_rising", "est_hz", "median_dt_ms", "t_first_s", "t_last_s"])
        return pd.DataFrame(out).sort_values(["n_rising"], ascending=False).reset_index(drop=True)


    def _plot_ttl_raster(self, events_csv_path: Path, max_points_per_line: int = 30000,
                        title: str = "TTL rising edges (raster)"):
        df = pd.read_csv(events_csv_path)
        df_on = df[df["state"] == 1].copy()

        lines = sorted(df_on["line"].unique().tolist())
        # Use actual Open Ephys line numbers for y-axis (not row indices) so the plot
        # matches the 'line' column in events.csv and manual_line_map entries.
        y_min = min(lines) - 0.5
        y_max = max(lines) + 0.5

        p = figure(
            width=1500,
            height=max(300, 22 * len(lines)),
            x_axis_label="Time (s)",
            y_axis_label="TTL line (Open Ephys line number)",
            title=title,
            tools="pan,wheel_zoom,box_zoom,reset,save",
            active_scroll="wheel_zoom",
            y_range=(y_min, y_max),
        )

        palette = Category10[10]
        rng = np.random.default_rng(0)

        for i, ln in enumerate(lines):
            s = df_on.loc[df_on["line"] == ln, "sample_number"].to_numpy(dtype=np.int64)
            s.sort()
            if len(s) > max_points_per_line:
                pick = rng.choice(len(s), size=max_points_per_line, replace=False)
                order = np.argsort(s[pick])
                idx = pick[order]  # original rising-edge indices
                s = s[pick][order]
            else:
                idx = np.arange(len(s))

            t = s / float(self.sample_rate)
            y = np.full_like(t, fill_value=float(ln), dtype=float)
            source = ColumnDataSource(data=dict(
                x=t,
                y=y,
                time_s=t,
                line_num=np.full_like(t, ln, dtype=np.int32),
                index=idx.astype(np.int32),
                sample_number=s.astype(np.int64),
            ))
            p.scatter(
                x="x", y="y", size=3, alpha=0.55,
                color=palette[i % len(palette)], legend_label=f"line {ln}",
                source=source
            )

        p.add_tools(HoverTool(
            tooltips=[
                ("time (s)", "@time_s{0.000}"),
                ("line", "@line_num"),
                ("index", "@index"),
                ("sample_number", "@sample_number"),
            ]
        ))
        p.legend.click_policy = "hide"
        show(p)
        return p

    def _parse_edge_index(self, s: str, n_edges: int) -> int:
        """
        Parse user input for an edge index.
        Accepts:
        - integers: "0", "123"
        - negative python indices: "-1" (last), "-2", ...
        - tokens: "N-1", "n-1", "last", "end"
        - "N" or "n" will be interpreted as N-1 (common user intent)
        Returns a valid index in [0, n_edges-1].
        """
        raw = (s or "").strip().lower()
        if raw in ("last", "end"):
            return n_edges - 1
        if raw in ("n-1", "n − 1", "n–1", "n—1", "n - 1"):
            return n_edges - 1
        if raw in ("n",):
            return n_edges - 1

        # handle forms like "N-1" (allow unicode minus variants/spaces)
        if raw.replace(" ", "") in ("n-1", "n−1", "n–1", "n—1"):
            return n_edges - 1

        # plain integer?
        try:
            idx = int(raw)
        except ValueError:
            raise ValueError(
                f"Could not parse index '{s}'. Use an integer (e.g., 0, 15, -1) or 'last' / 'N-1'."
            )

        # python-style negative indices
        if idx < 0:
            idx = n_edges + idx  # e.g. -1 => n_edges-1

        if idx < 0 or idx >= n_edges:
            raise ValueError(f"Index {idx} out of range for N={n_edges} rising edges (valid: 0..{n_edges-1}).")

        return idx

    def _manual_ttl_map_and_window(
        self,
        events_csv_path: Path,
        arena_channel_name: str = "Arena_TTL",
        required_roles=("Arena_TTL", "L_eye_TTL", "R_eye_TTL"),
        save_sidecar: bool = True,
    ) -> tuple[dict, dict]:
        """
        Interactive fallback:
        1) show summary + raster
        2) ask user to map roles -> lines
        3) ask user to choose arena start/end (by rising-edge index or sample_number)
        Returns:
        manual_line_map: {role_name: line_int}
        arena_window: {"arena_start_timestamp": int, "arena_end_timestamp": int, "arena_start_index": int}
        """
        events_csv_path = Path(events_csv_path)

        summary = self._summarize_ttl_lines_from_events_csv(events_csv_path)
        print("\nTTL line summary (rising edges):")
        print(summary.to_string(index=False))

        print("\nOpening raster plot (toggle lines via legend click)...")
        self._plot_ttl_raster(events_csv_path, title=f"{self.block_num} TTL raster")

        # --- role mapping ---
        print("\nManual mapping: assign Open Ephys digital 'line' numbers to roles.")
        manual_line_map = {}

        # Arena (required)
        val = input(f"Enter line number for {arena_channel_name}: ").strip()
        if val != "":
            manual_line_map[arena_channel_name] = int(val)

        # Eye channels: user selects both together, we auto-detect L vs R by matching event count to video frame count
        eye_lines_raw = input(
            "Enter the two line numbers for eye cameras (comma-separated, order doesn't matter): "
        ).strip()
        if eye_lines_raw:
            eye_line_nums = [int(x.strip()) for x in eye_lines_raw.split(",") if x.strip()]
            if len(eye_line_nums) != 2:
                raise ValueError("Exactly two line numbers required for eye cameras.")
            line_a, line_b = eye_line_nums
            if line_a == line_b:
                raise ValueError("The two eye line numbers must be different.")

            df_events = pd.read_csv(events_csv_path)
            df_on = df_events[df_events["state"] == 1]
            count_a = len(df_on[df_on["line"] == line_a])
            count_b = len(df_on[df_on["line"] == line_b])

            # Use frame counts from handle_eye_videos() when available; otherwise try opening videos once
            left_frame_count = getattr(self, 'le_frame_count', None)
            right_frame_count = getattr(self, 're_frame_count', None)
            if (left_frame_count is None or right_frame_count is None or left_frame_count <= 0 or right_frame_count <= 0):
                if self.le_videos and len(self.le_videos) > 0 and self.re_videos and len(self.re_videos) > 0:
                    cap_l = cv2.VideoCapture(str(self.le_videos[0]))
                    cap_r = cv2.VideoCapture(str(self.re_videos[0]))
                    left_frame_count = int(cap_l.get(cv2.CAP_PROP_FRAME_COUNT))
                    right_frame_count = int(cap_r.get(cv2.CAP_PROP_FRAME_COUNT))
                    cap_l.release()
                    cap_r.release()
                else:
                    left_frame_count = right_frame_count = None
            if left_frame_count is not None and right_frame_count is not None:
                print(f"  Left eye video: {left_frame_count} frames | Right eye video: {right_frame_count} frames")
            print(f"  Line {line_a}: {count_a} events | Line {line_b}: {count_b} events")

            if (left_frame_count is not None and right_frame_count is not None
                    and left_frame_count > 0 and right_frame_count > 0):
                # Assign by closest match: L_eye_TTL = line closer to left count, R_eye_TTL = line closer to right
                diff_a_as_left = abs(count_a - left_frame_count) + abs(count_b - right_frame_count)
                diff_a_as_right = abs(count_a - right_frame_count) + abs(count_b - left_frame_count)
                if diff_a_as_left <= diff_a_as_right:
                    manual_line_map["L_eye_TTL"] = line_a
                    manual_line_map["R_eye_TTL"] = line_b
                    print(f"  Auto-assigned: L_eye_TTL=line {line_a}, R_eye_TTL=line {line_b}")
                else:
                    manual_line_map["L_eye_TTL"] = line_b
                    manual_line_map["R_eye_TTL"] = line_a
                    print(f"  Auto-assigned: L_eye_TTL=line {line_b}, R_eye_TTL=line {line_a}")
            else:
                # Fallback: ask user which is which
                print("  (Could not read video frame counts; please specify which line is which.)")
                l_val = input(f"  Which line is L_eye_TTL? ({line_a} or {line_b}): ").strip()
                r_val = input(f"  Which line is R_eye_TTL? ({line_a} or {line_b}): ").strip()
                manual_line_map["L_eye_TTL"] = int(l_val)
                manual_line_map["R_eye_TTL"] = int(r_val)

        # allow additional optional roles
        while True:
            more = input("Add another role mapping? (y/n): ").strip().lower()
            if more != "y":
                break
            role = input("Role name (e.g., LED_driver, Stim_TTL): ").strip()
            line = int(input(f"Line number for {role}: ").strip())
            manual_line_map[role] = line

        if arena_channel_name not in manual_line_map:
            raise ValueError(f"You must map {arena_channel_name} for manual window selection.")
        if "L_eye_TTL" not in manual_line_map or "R_eye_TTL" not in manual_line_map:
            raise ValueError(
                "You must map both eye camera lines (L_eye_TTL and R_eye_TTL) for synchronization. "
                "Enter the two line numbers when prompted."
            )

        # --- arena window selection ---
        df = pd.read_csv(events_csv_path)
        df_on = df[(df["state"] == 1) & (df["line"] == manual_line_map[arena_channel_name])].copy()
        arena_samples = df_on["sample_number"].to_numpy(dtype=np.int64)
        arena_samples.sort()

        if len(arena_samples) < 2:
            raise ValueError(f"Arena line {manual_line_map[arena_channel_name]} has too few rising edges.")

        print(f"\nArena line {manual_line_map[arena_channel_name]} has {len(arena_samples)} rising edges.")
        print("Choose arena sync window.\n"
            "  'i' = index (rising-edge index 0..N-1)\n"
            "  's' = sample_number\n"
            "  'a' = automatic (detect pauses/breaks, like when channeldict is provided)\n")

        mode = input("Window selection mode (i/s/a) [i]: ").strip().lower() or "i"

        if mode == "a":
            # Automatic: detect pauses (gaps > threshold) and pick start/end
            gap_default = 1000.0
            gap_raw = input(
                f"Gap threshold (ms) for pause detection [{gap_default}]: "
            ).strip() or str(gap_default)
            gap_threshold_ms = float(gap_raw)

            diff_arr_ms = np.diff(arena_samples) / (self.sample_rate / 1000.0)
            arena_start_stop = np.where(diff_arr_ms > gap_threshold_ms)[0]
            option_count = len(arena_start_stop)

            if option_count == 0:
                raise ValueError(
                    f"No gaps > {gap_threshold_ms} ms found. "
                    "Try a lower threshold or use manual mode (i/s)."
                )
            if option_count == 1:
                # Single break: use before and after
                br = arena_start_stop[0]
                arena_start_timestamp = int(arena_samples[0])
                arena_end_timestamp = int(arena_samples[-1])
                arena_start_index = 0
                print(f"Found 1 break at index {br}; using full range.")
            elif option_count == 2:
                arena_start_timestamp = int(arena_samples[arena_start_stop[0] + 1])
                arena_end_timestamp = int(arena_samples[arena_start_stop[1]])
                arena_start_index = int(arena_start_stop[0]) + 1
                print(f"Found 2 breaks; arena window: sample {arena_start_timestamp} to {arena_end_timestamp}")
            else:
                # Pick largest gap between consecutive breaks
                ind_max_diff = int(np.argmax(np.diff(arena_start_stop)))
                start_ind = int(arena_start_stop[ind_max_diff])
                end_ind = int(arena_start_stop[ind_max_diff + 1])
                arena_start_timestamp = int(arena_samples[start_ind + 1])
                arena_end_timestamp = int(arena_samples[end_ind])
                arena_start_index = start_ind + 1
                print(
                    f"Found {option_count} breaks; used largest gap (indices {start_ind}-{end_ind}). "
                    f"Arena window: sample {arena_start_timestamp} to {arena_end_timestamp}"
                )

        elif mode == "i":
            start_raw = input("Start rising-edge index (e.g., 0): ").strip()
            end_raw = input("End rising-edge index (e.g., -1, last, N-1): ").strip()

            start_i = self._parse_edge_index(start_raw, n_edges=len(arena_samples))
            end_i = self._parse_edge_index(end_raw, n_edges=len(arena_samples))

            if end_i < start_i:
                raise ValueError(f"End index ({end_i}) is before start index ({start_i}).")

            arena_start_timestamp = int(arena_samples[start_i])
            arena_end_timestamp = int(arena_samples[end_i])
            arena_start_index = start_i

        else:
            arena_start_timestamp = int(input("Start SAMPLE_NUMBER: ").strip())
            arena_end_timestamp = int(input("End SAMPLE_NUMBER: ").strip())
            # compute arena_start_index as closest edge >= start timestamp
            arena_start_index = int(np.searchsorted(arena_samples, arena_start_timestamp, side="left"))

        arena_window = dict(
            arena_start_timestamp=arena_start_timestamp,
            arena_end_timestamp=arena_end_timestamp,
            arena_start_index=arena_start_index
        )

        print("\nManual selection:")
        print("manual_line_map =", manual_line_map)
        print("arena_window    =", arena_window)

        if save_sidecar:
            sidecar = events_csv_path.parent / "ttl_manual_mapping.json"
            payload = {
                "block_path": str(self.block_path),
                "events_csv": str(events_csv_path),
                "sample_rate": float(self.sample_rate),
                "manual_line_map": manual_line_map,
                "arena_window": arena_window,
            }
            sidecar.write_text(json.dumps(payload, indent=2))
            print(f"Saved manual mapping sidecar: {sidecar}")

        return manual_line_map, arena_window

    def parse_open_ephys_events(
        self,
        align_to_zero: bool = True,
        auto_break_selection: bool = True,
        arena_channel_name: str = "Arena_TTL",
        overwrite: bool = False,
        # --- NEW ---
        interactive_on_fail: bool = True,
        gap_threshold_ms: float = 1000.0,
    ):
        """
        Wrapper that:
        1) tries the original auto-break parsing paradigm
        2) if it fails and interactive_on_fail=True, launches manual TTL mapping + window selection
            (via self._manual_ttl_map_and_window), then re-parses with overrides.
        """

        import numpy as np
        import pandas as pd

        print("running parse_open_ephys_events...")

        parsed_path = self.oe_path.parent / "parsed_events.csv"

        if overwrite is False and parsed_path.is_file():
            print(f"block {self.block_num} has a parsed events file, reading...")
            self.oe_events = pd.read_csv(str(parsed_path), index_col=0)

            z0 = self.oe_events[self.oe_events[str(arena_channel_name + "_frame")] == 0]
            if len(z0) == 0:
                raise ValueError(
                    f"Existing parsed_events.csv has no {arena_channel_name}_frame == 0. "
                    f"Re-run with overwrite=True."
                )
            self.arena_vid_first_t = z0[arena_channel_name].values[0]

            last_frame = np.nanmax(self.oe_events[str(arena_channel_name + "_frame")].values)
            zL = self.oe_events[self.oe_events[str(arena_channel_name + "_frame")] == last_frame]
            if len(zL) == 0:
                raise ValueError("Existing parsed_events.csv cannot find timestamp for last arena frame.")
            self.arena_vid_last_t = zL[arena_channel_name].values[0]
            
            # Check if LED_driver_fall column exists, if not, add it from events.csv
            if 'LED_driver_fall' not in self.oe_events.columns and self.channeldict is not None:
                # Find LED_driver line number
                led_driver_line = None
                for line, name in self.channeldict.items():
                    if name == 'LED_driver':
                        led_driver_line = line
                        break
                
                if led_driver_line is not None:
                    # Try to read from events.csv
                    # Use the same path structure as in the parsing code
                    events_csv_path = self.block_path / "oe_files" / self.oe_dirname / "events.csv"
                    if events_csv_path.exists():
                        try:
                            df_events = pd.read_csv(events_csv_path)
                            # Extract falling edges (state == 0) for LED_driver
                            df_offstate = df_events[df_events["state"] == 0]
                            led_falling_samples = df_offstate["sample_number"][df_offstate["line"] == led_driver_line].values
                            if len(led_falling_samples) > 0:
                                # Create Series with offset index to avoid conflicts
                                offset = 1000000
                                led_falling = pd.Series(
                                    led_falling_samples,
                                    index=range(offset, offset + len(led_falling_samples)),
                                    name="LED_driver_fall"
                                )
                                # Concatenate with existing oe_events
                                self.oe_events = pd.concat([self.oe_events, led_falling], axis=1)
                                print(
                                    f"Added {len(led_falling_samples)} LED_driver falling edges in memory. "
                                    f"parsed_events.csv was not rewritten (overwrite=False)."
                                )
                        except Exception as e:
                            print(f"Warning: Could not add falling edges from events.csv: {e}")

        else:
            # Create events.csv
            self.oe_events_to_csv(align_to_zero=align_to_zero)

            events_csv_path = self.block_path / "oe_files" / self.oe_dirname / "events.csv"
            ex_path = self.block_path / "oe_files" / self.oe_dirname / "parsed_events.csv"

            try:
                # ---- AUTO PATH (original paradigm) ----
                self.oe_events, self.arena_vid_first_t, self.arena_vid_last_t = self.oe_events_parser(
                    events_csv_path,
                    self.channeldict,
                    arena_channel_name=arena_channel_name,
                    export_path=ex_path,
                    auto_break_selection=auto_break_selection,
                    manual_line_map=None,
                    arena_window=None,
                    gap_threshold_ms=gap_threshold_ms,
                )
                print(f"created {ex_path} (auto)")

            except Exception as e:
                print("\n[AUTO PARSE FAILED]")
                print(f"Reason: {repr(e)}")

                if not interactive_on_fail:
                    raise

                # ---- MANUAL FALLBACK ----
                # NOTE: this method must exist on the class (as added previously)
                manual_line_map, arena_window = self._manual_ttl_map_and_window(
                    events_csv_path,
                    arena_channel_name=arena_channel_name,
                    required_roles=("Arena_TTL", "L_eye_TTL", "R_eye_TTL"),
                    save_sidecar=True,
                )

                self.oe_events, self.arena_vid_first_t, self.arena_vid_last_t = self.oe_events_parser(
                    events_csv_path,
                    self.channeldict,
                    arena_channel_name=arena_channel_name,
                    export_path=ex_path,
                    auto_break_selection=False,  # irrelevant when arena_window is provided
                    manual_line_map=manual_line_map,
                    arena_window=arena_window,
                    gap_threshold_ms=gap_threshold_ms,
                )
                print(f"created {ex_path} (manual override)")

        # Keep your existing downstream behavior (even though naming looks swapped)
        self.l_vid_first_t = self.oe_events["R_eye_TTL"].loc[self.oe_events["R_eye_TTL_frame"].idxmin()]
        self.l_vid_last_t = self.oe_events["R_eye_TTL"].loc[self.oe_events["R_eye_TTL_frame"].idxmax()]
        self.r_vid_first_t = self.oe_events["L_eye_TTL"].loc[self.oe_events["L_eye_TTL_frame"].idxmin()]
        self.r_vid_last_t = self.oe_events["L_eye_TTL"].loc[self.oe_events["L_eye_TTL_frame"].idxmax()]


    @staticmethod
    def get_closest_frame(timestamp, vid_timeseries, report_acc=None):
        """
        This function extracts a frame from a series so that it is as close as possible to a given timestamp
        :param timestamp: The time to match a frame to
        :param vid_timeseries: The time frames series to look at for a match
        :param report_acc: if set to 1, will report the accuracy of the match
        :return: index_of_lowest_diff , accuracy of match (if requested)
        """
        array = np.abs((vid_timeseries.to_numpy()) - timestamp)
        index_of_lowest_diff = np.argmin(array)
        if report_acc == 1:
            accuracy = abs(vid_timeseries[index_of_lowest_diff] - timestamp)
            return index_of_lowest_diff, accuracy
        else:
            return index_of_lowest_diff

    # ============================================================================
    # DEPRECATED SYNCHRONIZATION METHODS (Legacy - may be removed in future)
    # ============================================================================
    # [DEPRECATED] These methods are from older synchronization approaches.
    # The new synchronization pipeline is in block_synchronization.ipynb.
    # Some methods are still used by other notebooks (e.g., manual_outlier_annotation.ipynb)
    # and are kept for backward compatibility.

    def synchronize_block(self, export=True, overwrite=False):
        """
        [DEPRECATED] Old synchronization method.
        
        This method builds a synced_videos dataframe using arena video as anchor.
        Replaced by the new simple synchronization approach in block_synchronization.ipynb.
        
        Still used by: manual_outlier_annotation.ipynb (keep for compatibility).
        
        See: simple_sync_build() in block_synchronization.ipynb for the new approach.
        """
        # check if there is an exported version of the blocksync_df:
        if pathlib.Path(self.analysis_path / 'blocksync_df.csv').exists() and overwrite is False:
            self.blocksync_df = pd.read_csv(pathlib.Path(self.analysis_path / 'blocksync_df.csv'), engine='python')
            print('blocksync_df loaded from analysis folder')
            return self.blocksync_df
        else:
            print('creating blocksync_df')
        # define block_starts + block_ends
        start_time = max([self.arena_vid_first_t, self.r_vid_first_t, self.l_vid_first_t])
        end_time = min([self.arena_vid_last_t, self.r_vid_last_t, self.l_vid_last_t])

        # create a loop that goes over the series of arena timestamps between start and end of block:
        arena_tf = self.oe_events.query('@start_time < Arena_TTL < @end_time')[['Arena_TTL', 'Arena_TTL_frame']]
        r_eye_tf = self.oe_events.query('@start_time < Arena_TTL < @end_time or Arena_TTL != Arena_TTL')[
            ['R_eye_TTL', 'R_eye_TTL_frame']]
        r_eye_tf = r_eye_tf[np.invert(np.isnan(r_eye_tf.R_eye_TTL.values))]  # this removes nan values
        l_eye_tf = self.oe_events.query('@start_time < Arena_TTL < @end_time or Arena_TTL != Arena_TTL')[
            ['L_eye_TTL', 'L_eye_TTL_frame']]
        l_eye_tf = l_eye_tf[np.invert(np.isnan(l_eye_tf.L_eye_TTL.values))]  # this removes nan values
        # create a dataframe for the synchronization
        self.blocksync_df = pd.DataFrame(columns=['Arena_frame', 'L_eye_frame', 'R_eye_frame'],
                                         index=arena_tf.Arena_TTL)
        for i, t in enumerate(tqdm(arena_tf.Arena_TTL)):
            arena_frame = arena_tf.Arena_TTL_frame.iloc[i]
            l_eye_frame = l_eye_tf['L_eye_TTL_frame'].iloc[self.get_closest_frame(t, l_eye_tf['L_eye_TTL'])]
            r_eye_frame = r_eye_tf['R_eye_TTL_frame'].iloc[self.get_closest_frame(t, r_eye_tf['R_eye_TTL'])]
            self.blocksync_df.loc[t] = [arena_frame, l_eye_frame, r_eye_frame]
        print('created blocksync_df')
        if export:
            self.blocksync_df.to_csv(self.analysis_path / 'blocksync_df.csv')
            print(f'exported blocksync_df to {self.analysis_path}/ blocksync_df.csv')

    def synchronize_block_for_non_60fps_acquisition(self,
                                                    export=True,
                                                    overwrite=False,
                                                    target_frame_rate=60,
                                                    margin_of_error=0.1):
        """
        [DEPRECATED] Old synchronization method for non-60fps acquisitions.
        
        This method builds a synced_videos dataframe
        1. The arena video is used as anchor
        2. The different anchor timestamps are aligned with the closest frames of the other sources
        """
        # check if there is an exported version of the blocksync_df:
        if pathlib.Path(self.analysis_path / 'blocksync_df.csv').exists() and overwrite is False:
            self.blocksync_df = pd.read_csv(pathlib.Path(self.analysis_path / 'blocksync_df.csv'), engine='python')
            print('blocksync_df loaded from analysis folder')
            return self.blocksync_df
        else:
            print('creating blocksync_df')

        # define block_starts + block_ends
        start_time = max([self.arena_vid_first_t, self.r_vid_first_t, self.l_vid_first_t])
        end_time = min([self.arena_vid_last_t, self.r_vid_last_t, self.l_vid_last_t])

        # Step 1: Calculate the frame rate of the arena video
        arena_ttls = self.oe_events.query('@start_time < Arena_TTL < @end_time')['Arena_TTL']
        arena_ttl_diff = np.diff(arena_ttls)
        arena_frame_rate = self.sample_rate / np.median(arena_ttl_diff)

        if not (target_frame_rate - margin_of_error <= arena_frame_rate <= target_frame_rate + margin_of_error):
            print(f"Arena video frame rate is {arena_frame_rate:.2f} Hz. Adjusting to {target_frame_rate} FPS.")

            # Calculate frame interval for the target frame rate
            frame_interval = round(self.sample_rate / target_frame_rate)  # Samples per frame for target FPS
            new_arena_ttl = [arena_ttls.iloc[0]]  # Start with the first TTL

            for i in range(1, len(arena_ttls)):
                current_ttl = round(arena_ttls.iloc[i])
                previous_ttl = new_arena_ttl[-1]
                while current_ttl - previous_ttl > frame_interval:
                    previous_ttl += frame_interval
                    new_arena_ttl.append(previous_ttl)
                new_arena_ttl.append(current_ttl)

            arena_interpolated_ttls = pd.DataFrame({
                'Arena_TTL': new_arena_ttl
            })

        else:
            print(
                f"Arena video frame rate is {arena_frame_rate:.2f} Hz, within acceptable range. No adjustment needed.")
            arena_interpolated_ttls = self.oe_events.query('@start_time < Arena_TTL < @end_time')[['Arena_TTL']]

        # create a loop that goes over the series of arena timestamps between start and end of block:
        arena_tf = self.oe_events.query('@start_time < Arena_TTL < @end_time')[['Arena_TTL', 'Arena_TTL_frame']]
        r_eye_tf = self.oe_events.query('@start_time < Arena_TTL < @end_time or Arena_TTL != Arena_TTL')[
            ['R_eye_TTL', 'R_eye_TTL_frame']]
        r_eye_tf = r_eye_tf[np.invert(np.isnan(r_eye_tf.R_eye_TTL.values))]  # this removes nan values
        l_eye_tf = self.oe_events.query('@start_time < Arena_TTL < @end_time or Arena_TTL != Arena_TTL')[
            ['L_eye_TTL', 'L_eye_TTL_frame']]
        l_eye_tf = l_eye_tf[np.invert(np.isnan(l_eye_tf.L_eye_TTL.values))]  # this removes nan values
        # create a dataframe for the synchronization
        self.blocksync_df = pd.DataFrame(columns=['Arena_frame', 'L_eye_frame', 'R_eye_frame'],
                                         index=arena_interpolated_ttls.Arena_TTL)
        for i, t in enumerate(tqdm(arena_interpolated_ttls.Arena_TTL)):
            arena_frame = arena_tf['Arena_TTL_frame'].iloc[self.get_closest_frame(t, arena_tf['Arena_TTL'])]
            l_eye_frame = l_eye_tf['L_eye_TTL_frame'].iloc[self.get_closest_frame(t, l_eye_tf['L_eye_TTL'])]
            r_eye_frame = r_eye_tf['R_eye_TTL_frame'].iloc[self.get_closest_frame(t, r_eye_tf['R_eye_TTL'])]
            self.blocksync_df.loc[t] = [arena_frame, l_eye_frame, r_eye_frame]
        print('created blocksync_df')
        if export:
            self.blocksync_df.to_csv(self.analysis_path / 'blocksync_df.csv')
            print(f'exported blocksync_df to {self.analysis_path}/ blocksync_df.csv')

    def produce_drift_report(self):
        """
        [DEPRECATED] Old drift analysis method.
        Replaced by jitter analysis methods (get_jitter_reports, correct_jitter).
        """
        """
        Method to get an accuracy report for the blocksync_df created previously
        :return:
        """
        if self.blocksync_df is None:
            print('no blocksync created - please create it with the synchronize_block() method')
        # first, we create the column_map dict:
        l_key = [i for i in self.blocksync_df.columns if 'L' in i]
        r_key = [i for i in self.blocksync_df.columns if 'R' in i]
        l_values = [i for i in self.oe_events.columns if 'L_e' in i]
        r_values = [i for i in self.oe_events.columns if 'R_e' in i]
        l_values.append('L_eye_slip')
        r_values.append('R_eye_slip')
        column_map = {
            l_key[0]: l_values,
            r_key[0]: r_values
        }
        # now an acc_report df
        acc_report = self.blocksync_df.copy(deep=True)
        for col in ['L_eye_frame', 'R_eye_frame']:
            acc_report.insert(loc=0, column=column_map[col][2], value=np.nan)
            print(f'working on {col}...')
            for i, t in tqdm(enumerate(self.blocksync_df.index)):
                eye_frame = self.blocksync_df[col].iloc[i]
                frame_col = column_map[col][1]
                ttl_col = column_map[col][0]
                eye_loc = self.oe_events.query(f"{frame_col} == {eye_frame}").index[0]
                eye_timestamp = self.oe_events.loc[eye_loc, ttl_col]
                large = max(eye_timestamp, t)
                small = min(eye_timestamp, t)
                abs_diff = abs(large - small)
                acc_report.at[t, column_map[col][2]] = abs_diff
        return acc_report

    @staticmethod
    def video_mean_brightness(vid_path, threshold_value):
        """
        This method goes through a video and calculates the mean brightness value for each frame

        Parameters
        ----------
        :param vid_path: Pathlib.Path
            path to the video to be analyzed
        :param threshold_value: int
            before averaging, a threshold is applied (this helps find the LEDs)

        Returns:
        ----------

        :return: frame_val: np.array
            frame numbers and mean values after threshold
        """
        cap = cv2.VideoCapture(vid_path)
        all_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        flag = 0
        i = 0
        mean_values = []
        indexes = []

        while flag == 0:
            print('Frame number {} of {}'.format(i, all_frames), end='\r', flush=True)
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray[gray < threshold_value] = 0
            mean_brightness = cv2.mean(gray)[0]
            mean_values.append(mean_brightness)
            indexes.append(i)
            i += 1
        cap.release()
        cv2.destroyAllWindows()
        frame_val = np.array((indexes, mean_values))
        return frame_val

    @staticmethod
    def produce_frame_val_list(vid_paths, threshold_value):
        """
        Parameters
        ----------
        vid_paths: list of str
            a list of str paths to videos for analysis

        threshold_value: float
            the threshold to use in order to concentrate on LEDs

        Returns
        ----------
        frame_val_list:
            a list of mean pixel values for each frame after threshold

        """
        frame_val_list = []
        for vid in vid_paths:
            print(f'working on video {vid}')
            frame_val = BlockSync.video_mean_brightness(str(vid), threshold_value)
            frame_val_list.append(frame_val)
        print(f'done, frame_val_list contains {len(frame_val_list)} objects', flush=True)

        return frame_val_list

    # ============================================================================
    # ARENA SYNCHRONIZATION (Legacy - may be deprecated)
    # ============================================================================

    def synchronize_arena_timestamps(self, return_dfs=False, export_sync_df=True, get_only_anchor_vid=False):
        """
        This function reads the different arena timestamps files, chooses the longest as an anchor and fits
        frames corresponding with the closest timestamp to the anchor.
        It creates self.arena_sync_df and self.anchor_vid_name
        """
        if (self.analysis_path / 'arena_synchronization.csv').exists():
            print('arena_sync_df already exists, loading from file...')
            self.arena_sync_df = pd.read_csv(self.analysis_path / 'arena_synchronization.csv')
            if 'Unnamed: 0' in self.arena_sync_df.columns:
                self.arena_sync_df = self.arena_sync_df.drop(axis=1, labels='Unnamed: 0')
            return
        # read the timestamp files
        len_list = []
        df_list = []
        for p in self.arena_timestamps:
            if p.name != 'events.csv':
                df = pd.read_csv(p)
                df_list.append(df)
                len_list.append(len(df))

        # pick the longest as an anchor
        anchor_ind = len_list.index(max(len_list))
        anchor_vid = df_list[anchor_ind]
        self.anchor_vid_name = self.arena_vidnames[anchor_ind]

        if get_only_anchor_vid:
            return

        # now, check if the arena_synchronization df is already calculated:
        if pathlib.Path(self.analysis_path / 'arena_synchronization.csv').exists():
            print('arena_synchronization.csv was already created, loading it...')
            self.arena_sync_df = pd.read_csv(pathlib.Path(self.analysis_path / 'arena_synchronization.csv'))
        else:
            # construct a synchronization dataframe
            self.arena_sync_df = pd.DataFrame(data=[],
                                              columns=self.arena_vidnames,
                                              index=range(len(anchor_vid)))

            # populate the df, starting with the anchor:
            self.arena_sync_df[self.arena_sync_df.columns[anchor_ind]] = range(len(anchor_vid))
            vids_to_sync = list(self.arena_sync_df.drop(axis=1, labels=self.anchor_vid_name).columns)  # CHECK ME !!!!
            _ = df_list.pop(anchor_ind)
            df_to_sync = df_list
            # iterate over rows and videos to find the corresponding frames
            print('Synchronizing the different arena videos')
            if '0' in anchor_vid.columns:
                anchor_vid.rename(columns={'0': 'timestamp'}, inplace=True)
            for row in tqdm(self.arena_sync_df.index):
                anchor = anchor_vid.timestamp[row]
                for vid in range(len(df_to_sync)):
                    frame_num = self.get_closest_frame(anchor, df_to_sync[vid])
                    self.arena_sync_df.loc[row, vids_to_sync[vid]] = frame_num
            print(f'The anchor video used was "{self.anchor_vid_name}"')

        if return_dfs:
            return self.arena_sync_df, self.anchor_vid_name
        if export_sync_df:
            self.arena_sync_df.to_csv(self.analysis_path / 'arena_synchronization.csv')
            print(f'created arena_synchronization.csv in the block analysis folder')

    def create_arena_brightness_df(self, threshold_value, export=True):
        """
        This is a validation function for the previous synchronization steps and will produce
        self.arena_brightness_df if not already available

        Parameters
        ----------
        threshold_value: float
            the threshold to use in order to concentrate on LEDs

        export: binary
            if set to true, will export a dataframe to the analysis folder inside the block directory
        """
        if self.arena_brightness_df is not None:
            print('arena brightness df already exists')
            return

        elif self.arena_sync_df is None:
            print('no arena synchronization step performed - running it now...')
            self.synchronize_arena_timestamps()
        if self.arena_frame_val_list is None:
            self.arena_frame_val_list = BlockSync.produce_frame_val_list(self.arena_videos, threshold_value)

        # arrange into dataframe:
        self.arena_brightness_df = pd.DataFrame(index=self.arena_sync_df[self.anchor_vid_name].values)
        for ind, vid in enumerate(self.arena_vidnames):
            vid_val_arr = _scipy_stats().zscore(self.arena_frame_val_list[ind][1])
            sync_list = self.arena_sync_df[vid].astype(int)
            sync_list[sync_list >= len(vid_val_arr)] = len(vid_val_arr) - 1
            self.arena_brightness_df.insert(loc=0,
                                            column=str(vid),
                                            value=vid_val_arr[sync_list])
        if export:
            self.arena_brightness_df.to_csv(self.block_path / 'analysis' / 'arena_brightness.csv')

    def validate_arena_synchronization(self, drop=None):
        if self.arena_brightness_df is None:
            print('No arena_brightness_df, run the create_arena_brightness_df method')
        x_axis = self.arena_brightness_df.index.values
        if drop is not None:
            columns = [c for c in self.arena_brightness_df.columns if drop not in c]
        else:
            columns = self.arena_brightness_df.columns
        bokeh_fig = figure(title=f'Block Number {self.block_num} Arena Video Synchronization Verify',
                           x_axis_label='Frame',
                           y_axis_label='Z_Score',
                           width=1500,
                           height=700
                           )
        color_list = ['orange', 'purple', 'teal', 'green', 'red']
        for ind, video in enumerate(columns):
            bokeh_fig.line(x_axis, self.arena_brightness_df[video],
                           legend_label=video,
                           line_width=1,
                           line_color=color_list[ind])
        show(bokeh_fig)

    def create_eye_brightness_df(self, threshold_value=30, export=True):
        """
        This method creates the l/r_eye_values lists, which represent the illumination level of eye video frames
        :param export: if true will export the df to csv
        :param threshold_value: The threshold value to use as mask before calculating brightness
        :return:
        """

        # first, check if the analysis folder contains the eye brightnes df:
        if pathlib.Path(self.analysis_path / 'eye_brightness_df.csv').exists():
            self.eye_brightness_df = pd.read_csv(pathlib.Path(self.analysis_path / 'eye_brightness_df.csv'),
                                                 index_col=0)
            print('eye_brightness_df loaded from analysis folder')
            return self.eye_brightness_df

        if self.eye_brightness_df is None:
            if self.le_frame_val_list is None:
                self.le_frame_val_list = self.produce_frame_val_list(self.le_videos, threshold_value)
            if self.re_frame_val_list is None:
                self.re_frame_val_list = self.produce_frame_val_list(self.re_videos, threshold_value)

            try:  # This is for legacy version of the produce_eye_brightness_values function
                self.l_eye_values = _scipy_stats().zscore(self.le_frame_val_list[0][1])
                self.r_eye_values = _scipy_stats().zscore(self.re_frame_val_list[0][1])
            except IndexError:
                self.l_eye_values = _scipy_stats().zscore(self.le_frame_val_list)
                self.r_eye_values = _scipy_stats().zscore(self.re_frame_val_list)

            df = self.blocksync_df.merge(
                right=pd.DataFrame(self.l_eye_values, columns=['L_values']).reset_index(),
                how='left',
                left_on='L_eye_frame',
                right_on='index')

            df = df.merge(
                right=pd.DataFrame(self.r_eye_values, columns=['R_values']).reset_index(),
                how='left',
                left_on='R_eye_frame',
                right_on='index')
            df = df.drop(labels=[i for i in df.columns if 'index' in i], axis=1)
            df.index = self.blocksync_df.index
            self.eye_brightness_df = df
            if export:
                self.eye_brightness_df.to_csv(self.analysis_path / 'eye_brightness_df.csv')
                print(rf'creating {self.analysis_path}/eye_brightness_df.csv')
        else:
            print('eye_brightness_df already exists')

    @staticmethod
    def blink_rising_edges_detector(b_series, f_series, threshold):
        """
        This function finds the rising edge of each blinking event in a list of frames' brightness values, but uses
        the differential instead of the absolute values for a clearer picture
        :param threshold:
        :param b_series: value of one brightness column from the eye_brightness_df object
        :param f_series: the frame numbers for the b_series (should be taken from the same DataFrame)
        :return: a list of indexes along the series which correspond with rising edges immediately after blinking events
        """
        # create the b_series object with indexes from the synchronized dataframe:
        b_series = pd.Series(data=b_series, index=f_series)
        # find events where the threshold is crossed and return their indexes:
        target_indices = np.insert(np.diff(b_series) > threshold, 0, 0)

        blink_indexes = b_series[target_indices].index

        # now reduce them to the first index in each cluster:
        rising_edges = []
        for i, f in enumerate(blink_indexes):
            try:
                if f + 1 == blink_indexes[i + 1]:
                    # print(f'{f} is before {blink_indexes[i+1]} so I continue')
                    continue
                else:
                    rising_edges.append(f + 1)
                    # print(f'found a rising edge on frame {f+1} with a brightness value of {b_series[f+1]}')
            except IndexError:
                print(f'index error on position {i} out of {len(blink_indexes)}')
        return rising_edges

    @staticmethod
    def find_min_dist(n, ls):
        """
        finds the organ from l with the minimal absolute distance to n
        :param n: number
        :param ls: list of numbers
        :return: the number from l which has the smallest absolute distance to n
        """
        n_arr = np.array([n] * len(ls))
        ls = np.array(ls)
        diff_arr = n_arr - ls
        lowest_dist_ind = np.argmin(abs(diff_arr))
        return ls[lowest_dist_ind]

    def get_eyes_diff_list(self, threshold):
        """
        [DEPRECATED] Old diff calculation method.
        Functionality replaced by jitter analysis pipeline.
        """
        r_rising = self.blink_rising_edges_detector(self.eye_brightness_df['R_values'].values,
                                                    self.eye_brightness_df['R_eye_frame'], threshold=threshold)
        l_rising = self.blink_rising_edges_detector(self.eye_brightness_df['L_values'].values,
                                                    self.eye_brightness_df['L_eye_frame'], threshold=threshold)
        rising_d = {
            'right': r_rising,
            'left': l_rising
        }
        if len(rising_d['right']) > len(rising_d['left']):
            k_shorter = 'left'
            k_longer = 'right'
        else:
            k_shorter = 'right'
            k_longer = 'left'

        sub_list = []
        for n in rising_d[k_shorter]:
            sub_list.append(self.find_min_dist(n, rising_d[k_longer]))

        self.eye_diff_list = rising_d[k_shorter] - np.array(sub_list)
        self.eye_diff_mode = _scipy_stats().mode(self.eye_diff_list)[0][0]

        # determine lag directionality
        if k_shorter == 'right':
            if self.eye_diff_mode < 0:
                self.lag_direction = ['right', 'early']
            else:
                self.lag_direction = ['right', 'late']
        else:
            if self.eye_diff_mode < 0:
                self.lag_direction = ['left', 'early']
            else:
                self.lag_direction = ['left', 'late']
        print(f'The suspected lag between eye cameras is {self.eye_diff_mode} with the direction {self.lag_direction}')

    # ============================================================================
    # DEPRECATED MANUAL CORRECTION METHODS
    # ============================================================================

    def fix_eye_synchronization(self):
        """
        [DEPRECATED] Old manual correction method.
        Replaced by shift_eye_df_by_index() in block_synchronization.ipynb.
        """

        df = self.eye_brightness_df
        if self.lag_direction[0] == 'right':
            to_shift = df[['R_eye_frame', 'R_values']].copy()
            df.loc[:, ['R_eye_frame', 'R_values']] = to_shift.shift(periods=-int(self.eye_diff_mode))
        else:
            to_shift = df[['L_eye_frame', 'L_values']].copy()
            df.loc[:, ['L_eye_frame', 'L_values']] = to_shift.shift(periods=-int(self.eye_diff_mode))
        self.manual_sync_df = df
        print('created manual_sync_df attribute for the block')

    def move_eye_sync_manual(self, cols_to_move, step):
        """
        [DEPRECATED] Old manual sync movement method.
        Replaced by shift_eye_df_by_index() in block_synchronization.ipynb.
        """

        df = self.manual_sync_df
        to_shift = df[cols_to_move].copy()
        df.loc[:, cols_to_move] = to_shift.shift(periods=step)
        self.manual_sync_df = df

    def get_blink_frames_manual(self, threshold=-35):
        """
        [DEPRECATED] Old manual blink detection method.
        Replaced by find_led_blink_frames() and remove_led_blinks_from_eye_df().
        """

        """This is a utility function which detects rising edges for manual synchronization of eyes and arena"""
        r_rising = self.blink_rising_edges_detector(self.manual_sync_df['R_values'].values,
                                                    self.manual_sync_df['R_eye_frame'], threshold=threshold)
        l_rising = self.blink_rising_edges_detector(self.manual_sync_df['L_values'].values,
                                                    self.manual_sync_df['L_eye_frame'], threshold=threshold)
        dict_rising = {'left': l_rising,
                       'right': r_rising}
        return dict_rising

    def full_sync_verification(self, ms_axis=True, with_arena=True):
        """
        [DEPRECATED] Old verification method.
        Replaced by verify_final_df_against_sources() and sanity_plot_final_df() in block_synchronization.ipynb.
        """
        """
        Run this step before "export_manual_sync_df" to view the synchronization of the arena in relation to eyes,
        if further movements are necessary use "Move_eye_sync_manual" and run again -
        only export when this step gives a synchronized plot
        """
        if ms_axis:
            x_axis = self.manual_sync_df['Arena_TTL'] / (self.sample_rate / 1000)
            x_axis_label = 'Milliseconds'
        else:
            x_axis = self.manual_sync_df.index
            x_axis_label = 'Frame count (from arena first frame)'
        bokeh_fig = figure(title=f'self Number {self.block_num} Full Synchronization Verification',
                           x_axis_label='Frame',
                           y_axis_label='Brightness Z_Score',
                           width=1500,
                           height=700
                           )
        color_list = ['orange', 'purple', 'teal', 'green', 'yellow']
        if with_arena:
            arena_br = self.arena_brightness_df.iloc[self.manual_sync_df['Arena_frame']]
            for ind, video in enumerate(arena_br.columns):
                bokeh_fig.line(x_axis, arena_br[video],
                               legend_label=video,
                               line_width=1,
                               line_color=color_list[ind])
        else:
            bokeh_fig.line(x_axis, self.manual_sync_df['L_values'], legend_label='Left_eye_values', line_width=1,
                           line_color='blue')
            bokeh_fig.line(x_axis, self.manual_sync_df['R_values'], legend_label='Right_eye_values', line_width=1,
                           line_color='red')
        show(bokeh_fig)

    def export_manual_sync_df(self):
        """
        [DEPRECATED] Old manual sync export method.
        Replaced by export_final_sync_df() in block_synchronization.ipynb.
        """
        self.manual_sync_df.to_csv(self.analysis_path / 'manual_sync_df.csv')

    def import_manual_sync_df(self, align_zero=True):
        """
        [DEPRECATED] Old manual sync import method.
        Still used by: manual_outlier_annotation.ipynb (keep for compatibility).
        Replaced by load_final_sync_df() in block_synchronization.ipynb.
        """
        try:
            self.manual_sync_df = pd.read_csv(self.analysis_path / 'manual_sync_df.csv')
            if 'Unnamed: 0' in self.manual_sync_df.columns:
                self.final_sync_df = self.manual_sync_df.drop(axis=1, labels='Unnamed: 0')
            else:
                self.final_sync_df = self.manual_sync_df
            # create a joint x-axis with ms timebase for later use
            if align_zero:
                self.ms_axis = self.final_sync_df['Arena_TTL'].values / (self.sample_rate / 1000)
            else:
                self.ms_axis = (self.final_sync_df['Arena_TTL'].values -
                                self.final_sync_df['Arena_TTL'].values[0]) / (self.sample_rate / 1000)
        except FileNotFoundError:
            print(f'there is no manual sync file for block {self.block_num}, manually sync the block')

    @staticmethod
    def interpolate_nan(data):
        """
        Interpolate NaN values in the input data.

        Parameters:
        - data (numpy array): The input data array.

        Returns:
        - numpy array: The data with NaN values interpolated.
        """
        nan_indices = np.isnan(data)
        not_nan_indices = ~nan_indices
        data[nan_indices] = np.interp(np.flatnonzero(nan_indices), np.flatnonzero(not_nan_indices),
                                      data[not_nan_indices])
        return data

    def high_pass_frequency_filter(self, data, sampling_rate, cutoff_frequency, order=4):
        """
        Apply a high-pass Butterworth filter to the input data.

        Parameters:
        - data (numpy array): The input data array.
        - sampling_rate (float): The sampling rate of the input data.
        - cutoff_frequency (float): The cutoff frequency for the high-pass filter.
        - order (int): The order of the Butterworth filter (default is 4).

        Returns:
        - numpy array: The high-pass filtered data array.
        """
        # Interpolate NaN values in the input data
        data = self.interpolate_nan(data)

        # Normalize the cutoff frequency
        normalized_cutoff = cutoff_frequency / (0.5 * sampling_rate)

        # Design a high-pass Butterworth filter in second-order sections (SOS)
        sos = _scipy_signal().butter(order, normalized_cutoff, btype='high', analog=False, output='sos')

        # Apply the SOS filter to the data
        filtered_data = _scipy_signal().sosfilt(sos, data)

        return filtered_data

    @staticmethod
    def eye_tracking_analysis(
        dlc_video_analysis_csv,
        uncertainty_thr,
        *,
        fit_report=None,
        perimeter=None,
    ):
        """
        :param dlc_video_analysis_csv: the csv output of a dlc analysis of one video, already read by pandas with header=1
        :param uncertainty_thr: The confidence P value to use as a threshold for datapoint validity in the analysis
        :param fit_report: optional dict populated in-place with yield/likelihood stats
        :param perimeter: optional pupil physiological bound ``{"shape":"rect"|"circle", …}``
            in raw video coordinates; Pupil keypoints outside are dropped before the fit
        :returns ellipse_df: a DataFrame of ellipses parameters (center, width, height, phi, size) for each video frame

        """
        from eye_tracking_system_tools.preprocessing.pupil_perimeter import (
            mask_pupil_keypoints_outside_perimeter,
            normalize_perimeter,
            perimeter_summary,
        )

        # import the dataframe and convert it to floats
        data = dlc_video_analysis_csv
        data = data.iloc[1:].apply(pd.to_numeric)

        # sort the pupil elements to dfs: x and y, with p as probability
        pupil_elements = np.array([x for x in data.columns if 'Pupil' in x])

        # get X coords
        pupil_xs_before_flip = data[pupil_elements[np.arange(0, len(pupil_elements), 3)]]

        # flip the data around the midpoint of the x-axis (shooting the eye through a camera flips right and left)
        # side-step an old flip convention
        #pupil_xs = 320 * 2 - pupil_xs_before_flip
        pupil_xs = pupil_xs_before_flip
        # get Y coords (no need to flip as opencv conventions already start with origin at top left of frame
        # and so, positive Y is maintained as up in a flipped image as we have)
        pupil_ys = data[pupil_elements[np.arange(1, len(pupil_elements), 3)]]
        pupil_ps = data[pupil_elements[np.arange(2, len(pupil_elements), 3)]]

        # rename dataframes for masking with p values of bad points:
        pupil_ps = pupil_ps.rename(columns=dict(zip(pupil_ps.columns, pupil_xs.columns)))
        pupil_ys = pupil_ys.rename(columns=dict(zip(pupil_ys.columns, pupil_xs.columns)))
        good_points = pupil_ps > uncertainty_thr
        pupil_xs = pupil_xs[good_points]
        pupil_ys = pupil_ys[good_points]

        peri = normalize_perimeter(perimeter)
        n_perim_masked = 0
        if peri is not None:
            pupil_xs, pupil_ys, n_perim_masked = mask_pupil_keypoints_outside_perimeter(
                pupil_xs, pupil_ys, peri
            )
            print(
                f"pupil perimeter filter ({perimeter_summary(peri)}): "
                f"masked {n_perim_masked} keypoint(s)"
            )

        # Do the same for the edges
        edge_elements = np.array([x for x in data.columns if 'edge' in x])
        edge_xs_before_flip = data[edge_elements[np.arange(0, len(edge_elements), 3)]]
        # side-step an old flip convention
        #edge_xs = 320 * 2 - edge_xs_before_flip
        edge_xs = edge_xs_before_flip
        edge_ys = data[edge_elements[np.arange(1, len(edge_elements), 3)]]
        edge_ps = data[edge_elements[np.arange(2, len(edge_elements), 3)]]
        edge_ps = edge_ps.rename(columns=dict(zip(edge_ps.columns, edge_xs.columns)))
        edge_ys = edge_ys.rename(columns=dict(zip(edge_ys.columns, edge_xs.columns)))
        # e = edge_ps < uncertainty_thr

        fit_rows = range(1, len(data) - 1)
        n_frames = max(0, len(data) - 2)
        n_fitted = 0
        n_insufficient_points = 0
        n_fit_failed = 0

        if fit_report is not None and n_frames > 0:
            likelihood_frames = list(fit_rows)
            all_likelihood = pd.concat(
                [pupil_ps.loc[likelihood_frames], edge_ps.loc[likelihood_frames]],
                axis=1,
            )
            all_values = all_likelihood.to_numpy(dtype=float).ravel()
            all_values = all_values[~np.isnan(all_values)]
            used_values = all_values[all_values > uncertainty_thr]
            fit_report["uncertainty_thr"] = float(uncertainty_thr)
            fit_report["n_frames"] = int(n_frames)
            fit_report["mean_likelihood_all"] = (
                float(np.mean(all_values)) if all_values.size else float("nan")
            )
            fit_report["mean_likelihood_used"] = (
                float(np.mean(used_values)) if used_values.size else float("nan")
            )
        if fit_report is not None:
            fit_report["perimeter"] = peri
            fit_report["n_keypoints_masked_by_perimeter"] = int(n_perim_masked)

        # work row by row to figure out the ellipses
        # After header=1 + iloc[1:], pandas label ``row`` maps to video frame
        # ``row - 1`` (label 1 == video frame 0). Fit labels 1..N-2 => frames 0..N-3.
        ellipses = []
        caudal_edge_ls = []
        rostral_edge_ls = []
        eye_frames = []
        for row in tqdm(fit_rows):
            eye_frame = int(row) - 1
            eye_frames.append(eye_frame)
            # first, take all the values, and concatenate them into an X array
            x_values = pupil_xs.loc[row].values
            y_values = pupil_ys.loc[row].values
            X = np.c_[x_values, y_values]

            # now, remove nan values, and check if there are enough points to make the ellipse
            X = X[~ np.isnan(X).any(axis=1)]

            # if there are enough rows for a fit, make an ellipse
            if X.shape[0] > 5:
                try:
                    el = LsqEllipse().fit(X)
                    center, width, height, phi = el.as_parameters()
                    # Keep the ellipse column dtypes float64. A single complex
                    # parameter would upcast the whole DataFrame to complex128
                    # and CSV-export as "(x+0j)", which breaks Verify later.
                    vals = [center[0], center[1], width, height, phi]
                    if any(np.iscomplexobj(v) for v in vals):
                        raise ValueError("non-real ellipse parameters")
                    center_x = float(np.asarray(center[0]).real)
                    center_y = float(np.asarray(center[1]).real)
                    width = float(np.asarray(width).real)
                    height = float(np.asarray(height).real)
                    phi = float(np.asarray(phi).real)
                    # Geometry must be finite; phi may be NaN for near-circles.
                    if not all(
                        np.isfinite(v)
                        for v in (center_x, center_y, width, height)
                    ):
                        raise ValueError("non-finite ellipse parameters")
                    if not (width >= height > 0):
                        raise ValueError("invalid ellipse axes")
                    ellipses.append([center_x, center_y, width, height, phi])
                    n_fitted += 1
                except (IndexError, ValueError, TypeError, np.linalg.LinAlgError):
                    ellipses.append([np.nan, np.nan, np.nan, np.nan, np.nan])
                    n_fit_failed += 1
            else:
                ellipses.append([np.nan, np.nan, np.nan, np.nan, np.nan])
                n_insufficient_points += 1

            caudal_edge = [
                float(data['Caudal_edge'][row]),
                float(data['Caudal_edge.1'][row])
            ]
            rostral_edge = [
                float(data['Rostral_edge'][row]),
                float(data['Rostral_edge.1'][row])
            ]
            caudal_edge_ls.append(caudal_edge)
            rostral_edge_ls.append(rostral_edge)

        ellipse_df = pd.DataFrame(
            columns=['center_x', 'center_y', 'width', 'height', 'phi'],
            data=ellipses,
        )
        ellipse_df['eye_frame'] = eye_frames
        ellipse_df['dlc_frame'] = eye_frames
        ellipse_df = ellipse_df.set_index('eye_frame', drop=False)

        a = np.array(ellipse_df['height'][:])
        b = np.array(ellipse_df['width'][:])
        ellipse_size_per_frame = a * b * math.pi
        ellipse_df['ellipse_size'] = ellipse_size_per_frame
        ellipse_df['rostral_edge'] = rostral_edge_ls
        ellipse_df['caudal_edge'] = caudal_edge_ls
        ellipse_df[['caudal_edge_x', 'caudal_edge_y']] = pd.DataFrame(ellipse_df['caudal_edge'].tolist(),
                                                                      index=ellipse_df.index)
        ellipse_df[['rostral_edge_x', 'rostral_edge_y']] = pd.DataFrame(ellipse_df['rostral_edge'].tolist(),
                                                                        index=ellipse_df.index)

        if fit_report is not None:
            fit_report["n_fitted"] = int(n_fitted)
            fit_report["n_insufficient_points"] = int(n_insufficient_points)
            fit_report["n_fit_failed"] = int(n_fit_failed)
            fit_report["yield_pct"] = (
                float(100.0 * n_fitted / n_frames) if n_frames else float("nan")
            )

        print(f'\n ellipses calculation complete')
        if fit_report is not None:
            print(
                f"ellipse fit yield: {fit_report['yield_pct']:.1f}% "
                f"({fit_report['n_fitted']}/{fit_report['n_frames']} frames), "
                f"mean likelihood all={fit_report['mean_likelihood_all']:.3f}, "
                f"used={fit_report['mean_likelihood_used']:.3f}, "
                f"fit_failed={fit_report['n_fit_failed']}"
            )
        return ellipse_df

    # ============================================================================
    # DATA PROCESSING AND ANALYSIS
    # ============================================================================
    # [USED IN SYNC PIPELINE] These methods are used in the downstream pipeline

    def fit_eye_from_dlc(self, eye, dlc_path=None, threshold=0.95):
        """Fit one eye's ellipses from its DLC csv and merge them onto the sync table.

        Returns ``(eye_df, fit_report, dlc_csv_path)``; ``eye_df`` is what ``le_df``/``re_df``
        hold right after ``read_dlc_data`` (before jitter correction), with ``ms_axis``.
        Also sets ``le_csv``/``re_csv`` and ``le_ellipses``/``re_ellipses``.
        """
        if eye not in ("left", "right"):
            raise ValueError(f"eye must be 'left' or 'right', got {eye!r}")
        folder = self.l_e_path if eye == "left" else self.r_e_path
        path = resolve_dlc_csv(folder, dlc_path)
        csv = pd.read_csv(path, header=1, low_memory=False)

        from eye_tracking_system_tools.preprocessing.pupil_perimeter import (
            perimeter_summary,
            read_pupil_perimeters,
        )

        # analysis_path is ``block/analysis``; tolerate stub BlockSync objects in tests
        block_root = getattr(self, "block_path", None)
        if block_root is None and getattr(self, "analysis_path", None) is not None:
            block_root = Path(self.analysis_path).parent
        peri = None
        if block_root is not None:
            peri = read_pupil_perimeters(block_root).get(eye)
            if peri is not None:
                print(f"Applying saved pupil perimeter on {eye} DLC fit: {perimeter_summary(peri)}")

        stats: dict = {}
        ellipses = self.eye_tracking_analysis(csv, threshold, fit_report=stats, perimeter=peri)

        frame_col, other = ("L_eye_frame", "R_eye_frame") if eye == "left" else ("R_eye_frame", "L_eye_frame")
        eye_df = None
        try:
            eye_df = self.final_sync_df.drop(labels=['Arena_frame', other], axis=1)
        except AttributeError:
            print('Missing something, probably final_sync_df, have you gone through manual sync?')
        if eye_df is not None:
            # use frame numbers as the hooks to merge data and frame-timestamp relationships
            eye_df = eye_df.merge(ellipses, left_on=frame_col, right_index=True, how='left')
            eye_df['ms_axis'] = eye_df['Arena_TTL'] / (self.sample_rate / 1000)
        if eye == "left":
            self.le_csv, self.le_ellipses = csv, ellipses
        else:
            self.re_csv, self.re_ellipses = csv, ellipses
        return eye_df, stats, path

    def read_dlc_data(
        self,
        threshold_to_use=0.95,
        export=True,
        overwrite=False,
        le_dlc_path=None,
        re_dlc_path=None,
        threshold_left=None,
        threshold_right=None,
    ):
        """
        Method to read and analyze the dlc files and fit ellipses to create the le/re ellipses attributes of the block

        :param threshold_to_use: DLC likelihood cutoff for both eyes (a keypoint is used when its
            likelihood is strictly above it)
        :param threshold_left / threshold_right: per-eye cutoffs; each falls back to
            ``threshold_to_use`` when None. A hazy camera can give one eye systematically lower
            likelihoods for correctly placed points (PV_210 left eye, 2026-12-09).
        """
        thr_l = threshold_to_use if threshold_left is None else threshold_left
        thr_r = threshold_to_use if threshold_right is None else threshold_right
        # if the dataframes already exist, read them
        if ((self.analysis_path / 're_df.csv').exists()
                and (self.analysis_path / 'le_df.csv').exists()
                and overwrite is False):
            from eye_tracking_system_tools.preprocessing.block_sync_core import (
                load_eye_tracking_df_csv,
            )
            self.re_df = load_eye_tracking_df_csv(self.analysis_path / 're_df.csv')
            self.le_df = load_eye_tracking_df_csv(self.analysis_path / 'le_df.csv')
            # append ms_axis to df
            self.re_df['ms_axis'] = self.re_df['Arena_TTL'] / (self.sample_rate / 1000)
            self.le_df['ms_axis'] = self.le_df['Arena_TTL'] / (self.sample_rate / 1000)
            print('eye dataframes loaded from analysis folder')
            return

        self.le_df, le_stats, le_path = self.fit_eye_from_dlc("left", le_dlc_path, thr_l)
        self.re_df, re_stats, re_path = self.fit_eye_from_dlc("right", re_dlc_path, thr_r)
        self.le_dlc_path = le_path
        self.re_dlc_path = re_path
        self.dlc_ellipse_fit_report = {
            "left": {**le_stats, "dlc_csv": str(le_path)},
            "right": {**re_stats, "dlc_csv": str(re_path)},
        }
        print('created le / re dataframes')

        if export:
            print('exporting to analysis folder')
            self.re_df.to_csv(self.analysis_path / 're_df.csv')
            self.le_df.to_csv(self.analysis_path / 'le_df.csv')

    def calibrate_pixel_size_manual(self, known_dist, overwrite=False):
        """
        This function takes in a known distance in mm and returns a calculation of the pixel size in each video
        according to an ROI of given known distance in the L/R frames
        :param block: BlockSync object of a trial with eye videos
        :param known_dist: The distance to use for calibration measured in mm
        :param overwrite: If True will run the method even if the output df already exists
        :return: L and R values for pixel real-world size [in mm]
        """
        # first check if this calibration already exists for the block:
        if not overwrite:
            if (self.analysis_path / 'LR_pix_size.csv').exists():
                internal_df = pd.read_csv(self.analysis_path / 'LR_pix_size.csv')
                self.L_pix_size = internal_df.at[0, 'L_pix_size']
                self.R_pix_size = internal_df.at[0, 'R_pix_size']
                print("got the calibration values from the analysis folder")
                return

        # get the first frames of both eyes as reference images
        # define the eye VideoCaptures
        rcap = cv2.VideoCapture(self.re_videos[0])
        lcap = cv2.VideoCapture(self.le_videos[0])

        # get the second frames:
        lcap.set(1, 1)
        lret, lframe = lcap.read()
        rcap.set(1, 1)
        rret, rframe = rcap.read()
        if rret and lret:
            Rroi = cv2.selectROI(
                "select the area of the known measurement through the diagonal of the ROI", rframe)
            Lroi = cv2.selectROI(
                "select the area of the known measurement through the diagonal of the ROI", lframe)
        else:
            print('some trouble with the video retrieval, check paths and try again')
        R_dist = np.sqrt(Rroi[2] ** 2 + Rroi[3] ** 2)
        L_dist = np.sqrt(Lroi[2] ** 2 + Lroi[3] ** 2)

        self.L_pix_size = known_dist / L_dist
        self.R_pix_size = known_dist / R_dist

        cv2.destroyAllWindows()

        # save these values to a dataframe for re-initializing the block:
        internal_df = pd.DataFrame(columns=['L_pix_size', 'R_pix_size'])
        internal_df.at[0, 'L_pix_size'] = self.L_pix_size
        internal_df.at[0, 'R_pix_size'] = self.R_pix_size
        internal_df.to_csv(self.analysis_path / 'LR_pix_size.csv', index=False)
        print(f'exported to {self.analysis_path / "LR_pix_size.csv"}')

    def calibrate_pixel_size(self, known_dist, overwrite=False):
        """
        This function takes in a known distance in mm and returns a calculation of the pixel size in each video
        according to an ROI of given known distance in the L/R frames
        :param block: BlockSync object of a trial with eye videos
        :param known_dist: The distance to use for calibration measured in mm
        :param overwrite: If True will run the method even if the output df already exists
        :return: L and R values for pixel real-world size [in mm]
        """
        # first check if this calibration already exists for the block:
        if not overwrite:
            if (self.analysis_path / 'LR_pix_size.csv').exists():
                internal_df = pd.read_csv(self.analysis_path / 'LR_pix_size.csv')
                self.L_pix_size = internal_df.at[0, 'L_pix_size']
                self.R_pix_size = internal_df.at[0, 'R_pix_size']
                print("got the calibration values from the analysis folder")
                return

        # get the first frames of both eyes as reference images
        # define the eye VideoCaptures
        rcap = cv2.VideoCapture(self.re_videos[0])
        lcap = cv2.VideoCapture(self.le_videos[0])

        # get the second frames:
        lcap.set(1, 1)
        lret, lframe = lcap.read()
        rcap.set(1, 1)
        rret, rframe = rcap.read()
        if rret and lret:
            Rroi = cv2.selectROI(
                "select the area of the known measurement through the diagonal of the ROI", rframe)
            Lroi = cv2.selectROI(
                "select the area of the known measurement through the diagonal of the ROI", lframe)
        else:
            print('some trouble with the video retrieval, check paths and try again')
        R_dist = np.sqrt(Rroi[2] ** 2 + Rroi[3] ** 2)
        L_dist = np.sqrt(Lroi[2] ** 2 + Lroi[3] ** 2)

        self.L_pix_size = known_dist / L_dist
        self.R_pix_size = known_dist / R_dist

        cv2.destroyAllWindows()

        # save these values to a dataframe for re-initializing the block:
        internal_df = pd.DataFrame(columns=['L_pix_size', 'R_pix_size'])
        internal_df.at[0, 'L_pix_size'] = self.L_pix_size
        internal_df.at[0, 'R_pix_size'] = self.R_pix_size
        internal_df.to_csv(self.analysis_path / 'LR_pix_size.csv', index=False)
        print(f'exported to {self.analysis_path / "LR_pix_size.csv"}')

    def set_focal_length(self, left_eye_focal_length, right_eye_focal_length, overwrite=False):
        # first check if this calibration already exists for the block:
        if not overwrite:
            if (self.analysis_path / 'LR_focal_length.csv').exists():
                internal_df = pd.read_csv(self.analysis_path / 'LR_focal_length.csv')
                self.L_focal_length = internal_df.at[0, 'L_focal_length']
                self.R_focal_length = internal_df.at[0, 'R_focal_length']
                print("got the focal length values from the analysis folder")
                return

        self.L_focal_length = left_eye_focal_length
        self.R_focal_length = right_eye_focal_length

        # save these values to a dataframe for re-initializing the block:
        internal_df = pd.DataFrame(columns=['L_focal_length', 'R_focal_length'])
        internal_df.at[0, 'L_focal_length'] = self.L_focal_length
        internal_df.at[0, 'R_focal_length'] = self.R_focal_length
        internal_df.to_csv(self.analysis_path / 'LR_focal_length.csv', index=False)
        print(f'exported to {self.analysis_path / "LR_focal_length.csv"}')

    # jitter detection algorithm starts here:
    # The following functions deal with robustly removing lights-out frames from the video jitter analysis, could
    # expand these indices to bad video frame removal later:
    @staticmethod
    def rolling_window_z_scores(data, roll_w_size=120):
        """
        Detect threshold-crossing data points in a 1D data vector using a rolling window approach.

        Parameters:
        - data (numpy array): 1D data vector with values.
        - roll_w_size (int): Size, in samples, of the rolling window.

        Returns:
        - numpy array: A 1D array where each element is the relative z-score of the original value in its window
        """
        result = []
        len_data = len(data)

        for i in tqdm(range(0, len_data - roll_w_size + 1, roll_w_size)):
            window_data = data[i:i + roll_w_size]

            std_value = np.std(window_data)
            zscores = _scipy_zscore(window_data)

            # threshold_crossing_indices = np.where(window_data < std_value*threshold)[0]
            if i == 0:
                result = zscores
            else:
                result = np.concatenate([result, zscores])

        # Handle remaining elements after the last complete rolling window
        last_window_start = len_data - roll_w_size
        last_window_data = data[last_window_start:]

        std_value_last = np.std(last_window_data)
        zscores_last = _scipy_zscore(last_window_data)
        result = np.concatenate([result, zscores_last])

        return result

    def collect_lights_out_events(
        self,
        data,
        roll_w_size=1500,
        plot=False,
        plot_title='peak detector output',
        fps=60,
        min_led_interval_s=50.0,
        max_led_interval_s=70.0,
        min_spacing_s=30.0,
        first_peak_search_window_s=60.0,
        nominal_led_interval_s=60.0,
        frame_count=None,
        min_depth_zscore=5.0,
    ):
        """Identifies LED blink (lights-out) events from the given data.

        The number of possible LED blinks is at most floor(duration_seconds/60) + 1 to allow
        TTL arrival ambiguity (e.g. 121 s can be 2 or 3 events). The first peak is chosen from
        *all* detections in the first 60 s by best fit to a 60 s grid (no pre-cap), then the
        chain is built from that; if the chain exceeds N_max, the least prominent in the chain
        are dropped (the first peak is never dropped).

        Only minima whose z-score is at or below -min_depth_zscore are considered (i.e. brightness
        must drop at least min_depth_zscore standard deviations below the rolling mean) to reject noise.

        Args:
            data (list or array): The data containing light measurements.
            roll_w_size (int, optional): The window size for rolling z-score calculation. Defaults to 1500.
            plot (bool): when True, plots the output and detection results.
            plot_title (str): plot title for differentiation.
            fps (float): Frames per second (used to convert intervals to frames). Default 60.
            min_led_interval_s (float): Minimum interval between consecutive LED blinks (seconds). Default 50.
            max_led_interval_s (float): Maximum interval between consecutive LED blinks (seconds). Default 70.
            min_spacing_s (float): If two peaks are closer than this (seconds), treat as detection error. Default 30.
            first_peak_search_window_s (float): Only consider detections in the first N seconds as first-peak candidates. Default 60.
            nominal_led_interval_s (float): Ideal interval between LED blinks (seconds) for grid scoring. Default 60.
            frame_count (int, optional): Total frames in recording (e.g. block.le_frame_count). If None, len(data) is used.
            min_depth_zscore (float): Minimum depth of a valid blink: z-score at the minimum must be <= -min_depth_zscore. Default 5.0.
        Returns:
            tuple: (expanded_indices, peak_indices). expanded_indices are frame indices for removal
            (peak +/- 2); peak_indices are the center (minimum brightness) frame of each blink, for sync alignment.
        """
        print(f'data length is {len(data)}')
        data = np.asarray(data)
        if len(data) == 0:
            raise ValueError("Input data is empty")

        z_score_data = self.rolling_window_z_scores(data, roll_w_size=roll_w_size)
        z_score_data = z_score_data[:len(data)]
        print(f'z_score length is {len(z_score_data)}')

        if np.any(~np.isfinite(z_score_data)):
            print("Warning: z_score_data contains NaN or Inf values. Replacing with 0.")
            z_score_data = np.nan_to_num(z_score_data, nan=0.0, posinf=0.0, neginf=0.0)

        min_distance_frames = int(min_spacing_s * fps)
        min_led_frames = int(min_led_interval_s * fps)
        max_led_frames = int(max_led_interval_s * fps)
        nominal_interval_frames = int(nominal_led_interval_s * fps)
        first_window_frames = int(first_peak_search_window_s * fps)
        n_frames = len(z_score_data)

        # Max number of LED blinks: allow floor(duration/60) + 1 for TTL arrival ambiguity
        # (e.g. 121 s can be 2 events if TTL just before start, or 3 if TTL in first second)
        n_frames_for_duration = int(frame_count) if frame_count is not None else n_frames
        duration_s = n_frames_for_duration / fps
        N_max = max(1, int(duration_s // 60) + 1)

        # Detect local minima (peaks in -z_score) and get prominence (depth of each minimum).
        # Require height >= min_depth_zscore so z_score at minimum <= -min_depth_zscore (reject noise).
        neg_z = -1 * z_score_data
        raw_peaks, props = _scipy_find_peaks(
            neg_z,
            width=1,
            distance=min_distance_frames,
            prominence=(0, None),
            height=(min_depth_zscore, None),
        )
        prominence = props.get("prominence", np.ones(len(raw_peaks)))

        if len(raw_peaks) == 0:
            peak_indices = np.array([], dtype=int)
        else:
            # First-peak candidates: ALL raw peaks in the first 60 s (do not pre-cap by N_max here,
            # or we can drop the true first blink when it is not in "top N by prominence")
            first_candidates = raw_peaks[raw_peaks < first_window_frames]
            if len(first_candidates) == 0:
                first_candidates = np.array([raw_peaks[0]], dtype=int)
                print("  LED filter: no peak in first 60 s, using earliest detection as first peak")

            # Score each first-peak candidate by fit to ideal 60 s grid (mean distance to nearest raw peak)
            best_candidate = None
            best_score = np.inf
            for c in first_candidates:
                grid = c + np.arange(0, 1 + (n_frames - c) // nominal_interval_frames) * nominal_interval_frames
                grid = grid[grid < n_frames]
                if len(grid) == 0:
                    continue
                dists = np.min(np.abs(raw_peaks - grid[:, np.newaxis]), axis=1)
                score = float(np.mean(dists))
                if score < best_score:
                    best_score = score
                    best_candidate = c

            if best_candidate is None:
                peak_indices = np.array([raw_peaks[0]], dtype=int)
                print("  LED filter: no valid grid, using earliest detection as first peak")
            else:
                # Build chain from best first peak over ALL raw peaks (50-70 s intervals)
                kept = [int(best_candidate)]
                for p in np.sort(raw_peaks):
                    if p <= kept[-1]:
                        continue
                    interval = p - kept[-1]
                    if min_led_frames <= interval <= max_led_frames:
                        kept.append(int(p))
                peak_indices = np.asarray(kept, dtype=int)

                # If chain has more than N_max, drop the least prominent in the chain (never drop first peak)
                if len(kept) > N_max:
                    # prominence for each kept peak (by index into raw_peaks)
                    kept_prom = np.array([prominence[np.argmin(np.abs(raw_peaks - k))] for k in kept])
                    # sort by prominence descending; keep first peak + top (N_max-1) by prominence
                    order = np.argsort(kept_prom)[::-1]
                    first_idx = np.argmin(np.abs(peak_indices - best_candidate))
                    keep_mask = np.zeros(len(kept), dtype=bool)
                    keep_mask[first_idx] = True
                    remaining = [i for i in order if i != first_idx][: N_max - 1]
                    for i in remaining:
                        keep_mask[i] = True
                    peak_indices = np.sort(peak_indices[keep_mask])
                    print(f"  LED filter: trimmed to {N_max} peaks (max events = floor({duration_s:.0f}s/60)+1 = {N_max}); first peak from best 60 s fit in first {first_peak_search_window_s} s")
                elif len(kept) < len(raw_peaks):
                    print(f"  LED filter: kept {len(kept)} peaks (60 s grid from best first peak in first {first_peak_search_window_s} s)")

        # Expand to peak +/- 2 for removal
        if len(peak_indices) == 0:
            expanded_indices = np.array([], dtype=int)
        else:
            max_idx = len(z_score_data) - 1
            expanded_indices = np.sort(np.array([
                np.clip(peak_indices - 2, 0, max_idx),
                np.clip(peak_indices - 1, 0, max_idx),
                np.clip(peak_indices, 0, max_idx),
                np.clip(peak_indices + 1, 0, max_idx),
                np.clip(peak_indices + 2, 0, max_idx)
            ]).flatten())
            expanded_indices = np.unique(expanded_indices)

        if plot:
            from eye_tracking_system_tools.preprocessing import utility_functions as uf
            uf.bokeh_plotter([z_score_data], ['z_score'],
                             plot_name=plot_title,
                             x_axis='Frame',
                             y_axis='brightness Z score',
                             peaks=expanded_indices)

        return expanded_indices, np.asarray(peak_indices, dtype=int)

    def find_led_blink_frames(self, plot=False):
        """Detect LED blink frames for both eyes. Sets led_blink_frames_l/r (expanded, for removal)
        and led_blink_peak_frames_l/r (center of each blink, for sync alignment)."""
        try:
            r_vals = self.re_frame_val_list[0][1]
            l_vals = self.le_frame_val_list[0][1]
        except IndexError:
            print('hi new version')
            r_vals = self.re_frame_val_list
            l_vals = self.le_frame_val_list
        print('collecting left-eye data')
        l_expanded, l_peaks = self.collect_lights_out_events(
            data=l_vals,
            plot=plot,
            plot_title='Left eye peak detection output',
            frame_count=getattr(self, 'le_frame_count', None),
        )
        print("collecting right eye data")
        r_expanded, r_peaks = self.collect_lights_out_events(
            data=r_vals,
            plot=plot,
            plot_title='right eye peak detection output',
            frame_count=getattr(self, 're_frame_count', None),
        )
        self.led_blink_frames_l = l_expanded
        self.led_blink_frames_r = r_expanded
        self.led_blink_peak_frames_l = l_peaks
        self.led_blink_peak_frames_r = r_peaks

    @staticmethod
    def euclidean_distance(coord1, coord2):
        """
        Compute the Euclidean distance between two sets of (x, y) coordinates.

        Parameters:
        - coord1: Tuple or array-like, representing the first set of coordinates (x1, y1).
        - coord2: Tuple or array-like, representing the second set of coordinates (x2, y2).

        Returns:
        - distance: Euclidean distance between coord1 and coord2.
        """
        coord1 = np.array(coord1)
        coord2 = np.array(coord2)

        # Calculate the Euclidean distance
        distance = np.sqrt(np.sum((coord1 - coord2) ** 2))

        return distance

    @staticmethod
    def normxcorr2(template, image, mode="full"):
        """
        Computes the normalized cross-correlation between a template and an image.

        Parameters:
        - template (numpy.ndarray): The template array for cross-correlation.
        - image (numpy.ndarray): The image array on which cross-correlation is performed.
        - mode (str, optional): The mode parameter for the cross-correlation operation.
          Default is "full", indicating that the output is the full discrete linear cross-correlation of the inputs.

        Returns:
        - numpy.ndarray: The normalized cross-correlation result between the template and the image.

        Normalized cross-correlation is a measure of similarity between the template and sub-regions of the image.
        The function first normalizes the input arrays by subtracting their means and performs cross-correlation
        using fast Fourier transform (FFT) for efficiency. The result is then normalized by the standard deviations
        of the template and the image.

        Note: The function handles cases where divisions by zero or very close to zero might occur, setting the
        corresponding elements in the output to zero.
        """
        template = template - np.mean(template)
        image = image - np.mean(image)

        a1 = np.ones(template.shape)
        # Faster to flip up down and left right then use fftconvolve instead of scipy's correlate
        ar = np.flipud(np.fliplr(template))
        out = _fftconvolve(image, ar.conj(), mode=mode)

        image = _fftconvolve(np.square(image), a1, mode=mode) - \
                np.square(_fftconvolve(image, a1, mode=mode)) / (np.prod(template.shape))

        # Remove small machine precision errors after subtraction
        image[np.where(image < 0)] = 0

        template = np.sum(np.square(template))
        out = out / np.sqrt(image * template)

        # Remove any divisions by 0 or very close to 0
        out[np.where(np.logical_not(np.isfinite(out)))] = 0

        return out

    @staticmethod
    def get_roi_for_correlation(video_path):
        # Open the video file
        cap = cv2.VideoCapture(video_path)

        # Check if the video file is opened successfully
        if not cap.isOpened():
            print("Error: Could not open video file.")
            return

        # prompt user for ROI
        ret, frame = cap.read()
        roi = list(cv2.selectROI(frame))

        # make sure the ROI has an odd number of pixels
        if roi[2] % 2 == 0:
            roi[2] += 1
        if roi[3] % 2 == 0:
            roi[3] += 1

        cv2.destroyAllWindows()

        return roi

    def compute_cross_correlation(self, video_path, roi, correlate_with_first_frame=True):

        # sort roi coords
        x, y, w, h = tuple(roi)

        # Initialize variables
        ref_correlation_ind_xy = None
        top_correlation_values = []
        top_correlation_xy = []
        top_correlation_dist = []
        x_displacement = []
        y_displacement = []
        first_frame = None

        # Open the video file
        cap = cv2.VideoCapture(video_path)

        # Read the first frame
        ret, prev_frame = cap.read()

        # Convert to grayscale and extract ROI
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        prev_roi = prev_gray[y:y + h, x:x + w]

        # Read video frames and compute cross-correlation over time
        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        for _ in tqdm(range(num_frames), desc="Computing Cross-Correlation", unit="frame"):
            # for _ in tqdm.tqdm(range(1)):
            ret, frame = cap.read()

            if not ret:
                break
            # Convert to grayscale and extract ROI
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            roi_frame = gray_frame[y:y + h, x:x + w]
            if first_frame is None:
                first_frame = roi_frame
            correlation = self.normxcorr2(prev_roi, roi_frame)
            if correlate_with_first_frame:
                correlation = self.normxcorr2(first_frame, roi_frame)

            curr_max_coords = np.where(correlation == np.max(correlation))
            x_cur, y_cur = curr_max_coords[0][0], curr_max_coords[1][0]

            if ref_correlation_ind_xy is None:
                ref_correlation_ind_xy = [x_cur, y_cur]
                x_ref, y_ref = ref_correlation_ind_xy[0], ref_correlation_ind_xy[1]

            current_distance = self.euclidean_distance((x_cur, y_cur), (x_ref, y_ref))
            x_displacement.append(x_ref - x_cur)
            y_displacement.append(y_ref - y_cur)
            top_correlation_dist.append(current_distance)
            top_correlation_xy.append([x_cur, y_cur])
            top_correlation_values.append(np.max(correlation))

            # Update the previous frame and ROI
            prev_roi = roi_frame

        # Release the video capture object
        cap.release()

        # export the results as a dictionary
        result_dict = {
            'top_correlation_values': top_correlation_values,
            'top_correlation_dist': top_correlation_dist,
            'top_correlation_xy': top_correlation_xy,
            'y_displacement': y_displacement,
            'x_displacement': x_displacement
        }
        result_dict = self.sort_jitter_dict(result_dict)
        return result_dict

    @staticmethod
    def sort_jitter_dict(jitter_dict):
        """an internal method to sort out some mass"""
        curr_data = jitter_dict
        if 'top_correlation_xy' in curr_data.keys():
            top_corr_x = np.array(curr_data['top_correlation_xy'])[:, 0]
            top_corr_y = np.array(curr_data['top_correlation_xy'])[:, 1]
            curr_data['top_correlation_x'] = top_corr_x
            curr_data['top_correlation_y'] = top_corr_y
            del curr_data['top_correlation_xy']
        return curr_data

    # ============================================================================
    # JITTER CORRECTION AND ANALYSIS
    # ============================================================================
    # [USED IN SYNC PIPELINE] These methods are part of the jitter correction workflow

    def get_jitter_reports(self,
                           export=False,
                           overwrite=False,
                           remove_led_blinks=True,
                           sort_on_loading=True,
                           roi_dict=None):

        if (self.analysis_path / 'jitter_report_dict.pkl').exists() and overwrite is False:
            with open(self.analysis_path / 'jitter_report_dict.pkl', 'rb') as file:
                jitter_report_dict = pickle.load(file)
                if self.re_jitter_dict is None:
                    if sort_on_loading:
                        self.re_jitter_dict = self.sort_jitter_dict(jitter_report_dict['right_eye'])
                    else:
                        self.re_jitter_dict = jitter_report_dict['right_eye']
                if self.le_jitter_dict is None:
                    if sort_on_loading:
                        self.le_jitter_dict = self.sort_jitter_dict(jitter_report_dict['left_eye'])
                    else:
                        self.le_jitter_dict = jitter_report_dict['left_eye']
                print('jitter report loaded from analysis folder')
        else:
            if roi_dict is not None:
                # read pre-determined rois for each video
                left_eye_roi = roi_dict['left_roi']
                right_eye_roi = roi_dict['right_roi']
            else:
                # prompt the user for an ROI for each eye video
                left_eye_roi = self.get_roi_for_correlation(self.le_videos[0])
                right_eye_roi = self.get_roi_for_correlation(self.re_videos[0])

            # run the algorithm
            self.re_jitter_dict = self.compute_cross_correlation(self.re_videos[0], right_eye_roi)
            self.le_jitter_dict = self.compute_cross_correlation(self.le_videos[0], left_eye_roi)

        if remove_led_blinks:
            print('removing LED blink events...')
            self.find_led_blink_frames(plot=True)
            frames_to_remove_l = self.led_blink_frames_l
            frames_to_remove_r = self.led_blink_frames_r

            r_df = pd.DataFrame.from_dict(self.re_jitter_dict)
            r_df.iloc[frames_to_remove_r] = np.nan
            r_df.interpolate(inplace=True)
            l_df = pd.DataFrame.from_dict(self.le_jitter_dict)
            l_df.loc[frames_to_remove_l] = np.nan
            l_df.interpolate(inplace=True)

            self.le_jitter_dict = l_df.to_dict(orient='list')
            self.re_jitter_dict = r_df.to_dict(orient='list')

        if export:
            export_path = self.analysis_path / 'jitter_report_dict.pkl'
            jitter_report_dict = {

                'left_eye': self.le_jitter_dict,
                'right_eye': self.re_jitter_dict
            }

            with open(export_path, 'wb') as file:
                pickle.dump(jitter_report_dict, file)
            print(f'results saved to {export_path}')

        print('Got the jitter report - check out re/le_jitter_dict attributes')

    @staticmethod
    def plot_jitter_vectors(jitter_dict,
                            fig_suptitle=None,
                            num_ticks=None,
                            export_path=False):
        top_correlation_values = jitter_dict['top_correlation_values']
        top_correlation_dist = jitter_dict['top_correlation_dist']
        top_correlation_x = jitter_dict['top_correlation_x']
        top_correlation_y = jitter_dict['top_correlation_y']

        fig, axs = plt.subplots(3, 1, figsize=(20, 7), sharex=True, dpi=300, constrained_layout=False)
        fig.suptitle(fig_suptitle)
        x_axis = np.arange(len(top_correlation_values)) // 60
        if num_ticks is not None:
            x_ticker = np.round(np.linspace(x_axis[0], x_axis[-1], num_ticks))
        axs[0].plot(x_axis, top_correlation_values)
        axs[0].set_title('top correlation values')
        axs[0].set_ylabel('Corr score')
        if num_ticks is not None:
            axs[0].set_xticks(x_ticker)
        axs[0].grid(True, linestyle='dotted')
        axs[1].plot(x_axis, top_correlation_dist)
        axs[1].set_title('top correlation euclidean distance')
        axs[1].set_ylabel('distance [pixels]')
        if num_ticks is not None:
            axs[1].set_xticks(x_ticker)
        axs[1].grid(True, linestyle='dotted')
        _ = axs[2].plot(x_axis, top_correlation_x, label='Vertical (rows)')
        _ = axs[2].plot(x_axis, top_correlation_y, label='Horizontal (columns)')
        axs[2].set_title('XY coordinates of top correlation values')
        axs[2].set_ylabel('top corr coordinates')
        axs[2].set_xlabel('Seconds')
        axs[2].legend()
        if num_ticks is not None:
            axs[2].set_xticks(x_ticker)
        axs[2].grid(True, linestyle='dotted')
        if export_path is not False:
            fig.savefig(export_path)
        return fig

    def correct_jitter(self):
        """
        This function should correct the le/re dataframes such that for every frame both the x and y coordinates
        are shifted such that: corrected_x = original_x - median filtered displacement (from the jitter report)
        Blocks corrected before 2026-12-29 had the two axes exchanged; they are not redone by themselves.
        if verification_plot is True, prints out a report of before and after x_y coords for both eyes
        :return:
        """

        if self.re_df is None or self.le_df is None:
            raise RuntimeError(
                "le_df/re_df are missing. Run read_dlc_data() before correct_jitter()."
            )
        # first, check if this has already been done:
        if 'center_x_corrected' in self.re_df.columns:
            print('center_x_corrected already exists, no need to re-run jitter correction')
            return
        # for each eye, get the median displacement vector -> create a synced version of the correction
        # according to previous sync -> perform column based addition / subtraction to correct the jitter
        # -> measure std decline to validate correction
        # NOTE: the report counts rows first, so its 'x_displacement' is the picture's vertical
        # shift and its 'y_displacement' the horizontal one. The names are kept because reports
        # already on disk use them; the axes are put right here.
        # The report also starts at the video's second frame: its entry k belongs to frame k + 1.
        # The 0 put in front moves every entry to its own frame; frame 0 has no entry and gets 0.
        # right eye:
        rx_median_series = pd.Series(
            np.r_[0.0, _scipy_signal().medfilt(self.re_jitter_dict['y_displacement'], kernel_size=13)],
            name='x_correction')
        ry_median_series = pd.Series(
            np.r_[0.0, _scipy_signal().medfilt(self.re_jitter_dict['x_displacement'], kernel_size=13)],
            name='y_correction')
        r_correction_df = pd.concat([ry_median_series, rx_median_series], axis=1)
        r_corrected = self.re_df[['Arena_TTL', 'R_eye_frame', 'center_y', 'center_x']].set_index('R_eye_frame').merge(
            r_correction_df,
            how='left',
            left_index=True,
            right_index=True)
        r_corrected['center_y_corrected'] = r_corrected['center_y'] + r_corrected['y_correction']
        r_corrected['center_x_corrected'] = r_corrected['center_x'] + r_corrected['x_correction']

        print('The right eye std of the X coord was', np.std(r_corrected['center_x']))
        print('After correction it is:', np.std(r_corrected['center_x_corrected']))
        print('The right eye std of the Y coord was', np.std(r_corrected['center_y']))
        print('After correction it is:', np.std(r_corrected['center_y_corrected']))
        # left eye:
        lx_median_series = pd.Series(
            np.r_[0.0, _scipy_signal().medfilt(self.le_jitter_dict['y_displacement'], kernel_size=13)],
            name='x_correction')
        ly_median_series = pd.Series(
            np.r_[0.0, _scipy_signal().medfilt(self.le_jitter_dict['x_displacement'], kernel_size=13)],
            name='y_correction')
        l_correction_df = pd.concat([ly_median_series, lx_median_series], axis=1)
        l_corrected = self.le_df[['Arena_TTL', 'L_eye_frame', 'center_x', 'center_y']].set_index('L_eye_frame').merge(
            l_correction_df,
            how='left',
            left_index=True,
            right_index=True)
        l_corrected['center_y_corrected'] = l_corrected['center_y'] + l_corrected['y_correction']
        l_corrected['center_x_corrected'] = l_corrected['center_x'] + l_corrected['x_correction']

        print('\n The left eye std of the X coord was', np.std(l_corrected['center_x']))
        print('After correction it is:', np.std(l_corrected['center_x_corrected']))
        print('\n The left eye std of the Y coord was', np.std(l_corrected['center_y']))
        print('After correction it is:', np.std(l_corrected['center_y_corrected']))

        self.re_df = self.re_df.set_index('Arena_TTL').merge(
            r_corrected[['Arena_TTL', 'center_x_corrected', 'center_y_corrected']].set_index('Arena_TTL'),
            how='left',
            left_index=True,
            right_index=True)
        self.re_df = self.re_df.reset_index()
        self.le_df = self.le_df.set_index('Arena_TTL').merge(
            l_corrected[['Arena_TTL', 'center_x_corrected', 'center_y_corrected']].set_index('Arena_TTL'),
            how='left',
            left_index=True,
            right_index=True)
        self.le_df = self.le_df.reset_index()
        return

    @staticmethod
    def add_intermediate_elements(input_vector, gap_to_bridge):
        # Step 1: Calculate differences between each element
        differences = np.diff(input_vector)

        # Step 2: Add intervening elements based on the diff_threshold
        output_vector = [input_vector[0]]
        for i, diff in enumerate(differences):
            if diff < gap_to_bridge:
                # Add intervening elements
                output_vector.extend(range(input_vector[i] + 1, input_vector[i + 1]))

            # Add the next element from the original vector
            output_vector.append(input_vector[i + 1])

        return np.sort(np.unique(output_vector))

    def find_jittery_frames(self, eye, max_distance, diff_threshold, gap_to_bridge=6):

        # input checks
        if eye not in ['left', 'right']:
            print(f'eye can only be left/right, your input: {eye}')
            return None
        # eye setup
        if eye == 'left':
            jitter_dict = self.le_jitter_dict
            eye_frame_col = 'L_eye_frame'
        elif eye == 'right':
            jitter_dict = self.re_jitter_dict
            eye_frame_col = 'R_eye_frame'

        df_dict = {'left': self.le_df,
                   'right': self.re_df}

        df = pd.DataFrame.from_dict(jitter_dict)
        indices_of_highest_drift = df.query("top_correlation_dist > @max_distance").index.values
        diff_vec = np.diff(df['top_correlation_dist'].values)
        diff_peaks_indices = np.where(diff_vec > diff_threshold)[0]
        video_indices = np.concatenate((diff_peaks_indices, indices_of_highest_drift))
        print(f'the diff based jitter frame exclusion gives: {np.shape(diff_peaks_indices)}')
        print(f'the threshold based jitter frame exclusion gives: {np.shape(indices_of_highest_drift)}')

        # creates a bridged version of the overly jittery frames (to contend with single frame outliers)
        video_indices = self.add_intermediate_elements(video_indices, gap_to_bridge=gap_to_bridge)

        # This is the input you should give to the BlockSync.remove_eye_datapoints function
        # (which already maps it to the df)

        # translates the video indices to le/re dataframe rows
        df_indices_to_remove = df_dict[eye].loc[df_dict[eye][eye_frame_col].isin(video_indices)].index.values

        return df_indices_to_remove, video_indices

    def verify_large_jitter_removal_parameters(self, eye, max_distance, diff_threshold, gap_to_bridge=6):
        df_inds_to_remove, video_indices = self.find_jittery_frames(eye=eye,
                                                                    max_distance=max_distance,
                                                                    diff_threshold=diff_threshold,
                                                                    gap_to_bridge=6)
        if eye == 'left':
            df = pd.DataFrame.from_dict(self.le_jitter_dict)
        elif eye == 'right':
            df = pd.DataFrame.from_dict(self.re_jitter_dict)
        print(video_indices)
        if len(video_indices) < 1:
            # Lazy import to avoid circular dependency
            from eye_tracking_system_tools.preprocessing import utility_functions as uf
            uf.bokeh_plotter([df.top_correlation_dist], ['drift_distance'], peaks=video_indices)
        else:
            print('no indices were found to remove')
        print('If these parameters produce good results, run the "remove_large_jitter" function with them')

    def remove_large_jitter(self, eye, max_distance, diff_threshold, gap_to_bridge=6):
        df_inds_to_remove, video_indices = self.find_jittery_frames(eye=eye,
                                                                    max_distance=max_distance,
                                                                    diff_threshold=diff_threshold,
                                                                    gap_to_bridge=6)

        self.remove_eye_datapoints_based_on_video_frames(eye, indices_to_nan=video_indices)

    def remove_led_blinks_from_eye_df(self, export=True):
        """NaN LED-blink frames on le/re_df (notebook / explicit opt-in).

        Prefer cataloguing via ``noise_epochs.append_epochs(..., category='led_blink')``
        and ``apply_noise_epochs_to_block_csvs`` from the Sync GUI. This method remains
        for backward compatibility with notebooks.
        """

        columns_to_nan = ['center_x',
                          'center_y',
                          'center_y_corrected',
                          'center_x_corrected',
                          'phi',
                          'ellipse_size',
                          'width',
                          'height']
        for col in columns_to_nan:
            if col not in self.re_df.columns:
                raise ValueError(f'missing column {col}, come back when the dataframe is ready, \n \n \n '
                                 f'run the jitter correction func !!!!')

        if self.led_blink_frames_r is not None and self.led_blink_frames_l is not None:
            self.re_df.loc[self.re_df['R_eye_frame'].isin(self.led_blink_frames_r), columns_to_nan] = np.nan
            self.le_df.loc[self.le_df['L_eye_frame'].isin(self.led_blink_frames_l), columns_to_nan] = np.nan
            print('removed led blink data from le / re dataframes')
            if export:
                self.re_df.to_csv(self.analysis_path / 're_df.csv')
                self.le_df.to_csv(self.analysis_path / 'le_df.csv')
                print('exported nan filled dataframes to csv')
        else:
            print('run "find_led_blink_frames" first!')

        return

    def remove_eye_datapoints_based_on_video_frames(self, eye, indices_to_nan=np.array([]), export=False):
        """

        :param eye: The eye to remove indices from, either 'left' or 'right'
        :param indices_to_nan: numpy array of video frame numbers (indices) to remove from the dataframe
        :param export: if true, updates the corrected dataframe to a csv file
        :return:

        """

        if eye not in ['left', 'right']:
            print('eye can only be either "left" or "right"')
            return None

        columns_to_nan = ['center_x',
                          'center_y',
                          'center_y_corrected',
                          'center_x_corrected',
                          'phi',
                          'ellipse_size',
                          'width',
                          'height']

        if eye == 'left':
            self.le_df.loc[self.le_df['L_eye_frame'].isin(indices_to_nan), columns_to_nan] = np.nan

        elif eye == 'right':
            self.re_df.loc[self.re_df['R_eye_frame'].isin(indices_to_nan), columns_to_nan] = np.nan

        print(f'removed {len(indices_to_nan)} from the {eye} eye dataframe')

        if export:
            if export:
                if eye == 'left':
                    self.le_df.to_csv(self.analysis_path / 'le_df.csv')
                elif eye == 'right':
                    self.re_df.to_csv(self.analysis_path / 're_df.csv')

                    print('exported nan filled dataframes to csv')

        return

    # dataframe rotation functions:

    @staticmethod
    def rotate_frame_to_horizontal_with_interpolation(path_to_video_file, frame_number, ellipse_df, xflip=True,
                                                      output_path=None):
        """
        Rotate the specified frame from a video file to horizontal orientation with interpolation.

        Parameters:
        - path_to_video_file (str): Path to the video file.
        - frame_number (int): Frame number to be processed.
        - ellipse_df (pd.DataFrame): DataFrame containing ellipse parameters for each frame.
        - xflip (bool, optional): Flag to horizontally flip the frame (default is True).
        - output_path (str, optional): Path to save the output video file (default is None).

        Returns:
        - rotation_matrix (np.ndarray): The rotation matrix used for the transformation.
        - angle (float): The rotation angle applied to the frame.
        """
        # Read the video file
        cap = cv2.VideoCapture(path_to_video_file)

        # Check if the video file is opened successfully
        if not cap.isOpened():
            print("Error: Unable to open video file.")
            return None

        # Set the frame position
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        # Read the frame
        ret, frame = cap.read()

        # Check if the frame is read successfully
        if not ret:
            print(f"Error: Unable to read frame {frame_number}.")
            cap.release()
            return None

        # horizontally flip frame if applicable:
        if xflip:
            frame = cv2.flip(frame, 1)

        # get the original ellipse from the block dataframe
        if 'R_eye_frame' in ellipse_df.columns:
            current_frame_data = ellipse_df.iloc[ellipse_df.query('R_eye_frame == @frame_number').index[0]]
        elif 'L_eye_frame' in ellipse_df.columns:
            current_frame_data = ellipse_df.iloc[ellipse_df.query('L_eye_frame == @frame_number').index[0]]

        # Extract ellipse parameters
        try:
            center_x = int(current_frame_data['center_x'])
            center_y = int(current_frame_data['center_y'])
            width = int(current_frame_data['width'])
            height = int(current_frame_data['height'])
            phi = float(current_frame_data['phi'])

            # Draw the ellipse on the frame (table phi is radians; OpenCV wants degrees)
            phi_deg = float(np.degrees(phi)) if np.isfinite(phi) else 0.0
            cv2.ellipse(frame, (center_x, center_y), (width, height), phi_deg, 0, 360, (0, 255, 0), 2)
        except ValueError:
            print('could not paint ellipse, missing values')

        # Display the frame
        cv2.imshow("Original Frame", frame)

        # Prompt user to select two points
        print("Please select two points on the frame.")

        # Callback function for mouse events
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                points.append((x, y))

        # Set up the mouse callback
        cv2.setMouseCallback("Original Frame", mouse_callback)

        # Wait for the user to select two points
        points = []
        while len(points) < 2:
            cv2.waitKey(1)

        # Draw a line between the selected points
        cv2.line(frame, points[0], points[1], (0, 255, 0), 2)
        cv2.imshow("Line Drawn Frame", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # Calculate the rotation angle
        angle = np.arctan2(points[1][1] - points[0][1], points[1][0] - points[0][0]) * 180 / np.pi

        # Create rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D((frame.shape[1] // 2, frame.shape[0] // 2), angle, 1)
        # rotation_matrix[:,2] = 0

        # Generate and display video with 50 steps between original and rotated frames
        for step in range(51):
            alpha = step / 50.0
            current_rotation_matrix = cv2.getRotationMatrix2D(
                (frame.shape[1] // 2, frame.shape[0] // 2),
                angle * alpha,
                1
            )
            #   current_rotation_matrix[:,2] = 0
            rotated_frame = cv2.warpAffine(frame, current_rotation_matrix, (frame.shape[1], frame.shape[0]))

            cv2.imshow("Interpolated Rotated Frame", rotated_frame)

            cv2.waitKey(100)  # Adjust the wait time to control the playback speed

        # Release resources

        cap.release()
        cv2.destroyAllWindows()

        return rotation_matrix, angle

    def find_roundest_ellipse_frame(self, eye):
        # This is an old function - used as part of the
        if eye == 'left':
            df = self.le_df
            frame_col = 'L_eye_frame'
        elif eye == 'right':
            df = self.re_df
            frame_col = 'R_eye_frame'
        else:
            raise ValueError(f'eye can be only left/right - not {eye}')

        s = df.width / df.height
        closest_ind = np.argmin(np.abs(s - 1))  # find the index of the value closest to 1
        roundest_frame_num = df[frame_col].iloc[closest_ind]
        return roundest_frame_num

    def find_rotation_matrix(self, eye, xflip=True):

        roundest_ellipse_frame = self.find_roundest_ellipse_frame(eye)
        if eye == 'left':
            path_to_video = self.le_videos[0]
            ellipse_df = self.le_df
        elif eye == 'right':
            path_to_video = self.re_videos[0]
            ellipse_df = self.re_df
        else:
            raise ValueError(f'eye can be only left/right - not {eye}')

        rotation_matrix, angle = self.rotate_frame_to_horizontal_with_interpolation(path_to_video_file=path_to_video,
                                                                                    frame_number=roundest_ellipse_frame,
                                                                                    ellipse_df=ellipse_df,
                                                                                    xflip=xflip)

        print(f'{eye} rotation matrix: \n {rotation_matrix} \n {eye} rotation angle: \n {angle}')
        if eye == 'left':
            self.left_rotation_matrix = rotation_matrix
            self.left_rotation_angle = angle
        elif eye == 'right':
            self.right_rotation_matrix = rotation_matrix
            self.right_rotation_angle = angle

    @staticmethod
    def apply_rotation_around_center_to_df(eye_df, transformation_matrix, rotation_angle):
        """This is a static method for applying the transformation matrix
        to eye dataframes within a block class object"""
        original_centers = eye_df[['center_x_corrected', 'center_y_corrected']].values
        original_phi = eye_df['phi'].values
        M = transformation_matrix
        # apply the rotation to xy
        rotated_centers = np.dot(original_centers, M[:, :2].T) + M[:, 2]
        # Image rotation by ``rotation_angle`` degrees: keep stored phi in radians.
        rotated_phi = (original_phi + np.deg2rad(float(rotation_angle))) % np.pi

        eye_df['center_x_rotated'] = rotated_centers[:, 0]
        eye_df['center_y_rotated'] = rotated_centers[:, 1]
        eye_df['phi_rotated'] = rotated_phi

        return eye_df

    def rotate_data_according_to_frame_ref(self, eye):
        self.find_rotation_matrix(eye)
        if eye == 'left':
            self.le_df = self.apply_rotation_around_center_to_df(eye_df=self.le_df,
                                                                 transformation_matrix=self.left_rotation_matrix,
                                                                 rotation_angle=self.left_rotation_angle)
        elif eye == 'right':
            self.re_df = self.apply_rotation_around_center_to_df(eye_df=self.re_df,
                                                                 transformation_matrix=self.right_rotation_matrix,
                                                                 rotation_angle=self.right_rotation_angle)
        print(f'{eye} data rotated')

    def get_rotated_frame(self, frame_number, eye, xflip=True):
        """
        This is a method to get a rotated version of the frame for plotting and verification purposes
        :param frame_number:
        :param eye:
        :return:
        """
        if eye == 'left':
            path_to_video = self.le_videos[0]
            rotation_matrix = self.left_rotation_matrix
        elif eye == 'right':
            path_to_video = self.re_videos[0]
            rotation_matrix = self.right_rotation_matrix
        else:
            print('eye can only be left or right')
            return

        # Read the video file
        cap = cv2.VideoCapture(path_to_video)

        # Check if the video file is opened successfully
        if not cap.isOpened():
            print("Error: Unable to open video file.")
            return None

        # Set the frame position
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        # Read the frame
        ret, frame = cap.read()

        # Check if the frame is read successfully
        if not ret:
            print(f"Error: Unable to read frame {frame_number}.")
            cap.release()
            return None

        # horizontally flip frame if applicable:
        if xflip:
            frame = cv2.flip(frame, 1)

        rotated_frame = cv2.warpAffine(frame, rotation_matrix, (frame.shape[1], frame.shape[0]))
        return rotated_frame

    @staticmethod
    def duplicate_df_row_at_index(df, ind_to_duplicate, correct_ms=True, correct_oe_timestamps=True):
        """
        :param correct_ms: if true, will correct the ms_axis of eye data
        :param df: dataframe
        :param ind_to_duplicate: which row to duplicate, in iloc logic
        :return: longer df
        """
        # cut the df
        df_top = df.iloc[:ind_to_duplicate]
        df_bot = df.iloc[ind_to_duplicate:]
        # duplicate the row
        df_top = df_top.append(df_top.iloc[-1])
        df_longer = pd.concat([df_top, df_bot], ignore_index=False)
        if correct_ms:
            df_longer['ms_axis'].iloc[ind_to_duplicate:-1] = df_longer['ms_axis'].iloc[ind_to_duplicate + 1:].values
        if correct_oe_timestamps:
            df_longer['OE_timestamp'].iloc[ind_to_duplicate:-1] = df_longer['OE_timestamp'].iloc[
                                                                  ind_to_duplicate + 1:].values
        return df_longer.copy()

    @staticmethod
    def remove_df_row_at_index(df, ind_to_remove, correct_ms=True, correct_oe_timestamps=True):
        label_to_remove = df.index[ind_to_remove]
        original_ms_axis = df['ms_axis'].iloc[ind_to_remove:].values
        original_oe_axis = df['OE_timestamp'].iloc[ind_to_remove:].values
        df = df.drop(label_to_remove)
        if correct_ms:
            df['ms_axis'].iloc[ind_to_remove:] = original_ms_axis[:-1]
        if correct_oe_timestamps:
            df['OE_timestamp'].iloc[ind_to_remove:] = original_oe_axis[:-1]
        return df

    def correct_relative_eye_drift_based_on_LED_lights_out(self, verification_plots=True):
        """
        Corrects the relative eye drift based on LED lights going out.

        Parameters:
            verification_plots (bool): If True, verification plots are generated to visualize the detection.

        Returns:
            tuple: A tuple containing two pandas DataFrame objects, representing the corrected left and right eye data.
        """
        try:
            r_vals = self.re_frame_val_list[0][1]
            l_vals = self.le_frame_val_list[0][1]
        except IndexError:
            print('hi new version')
            r_vals = self.re_frame_val_list
            l_vals = self.le_frame_val_list
        l_blinks = self.led_blink_frames_l
        r_blinks = self.led_blink_frames_r
        chunks_r = np.insert(np.diff(r_blinks) > 10, 0, False)
        r_inds = np.insert(r_blinks[chunks_r], 0, r_blinks[0])
        chunks_l = np.insert(np.diff(l_blinks) > 10, 0, False)
        l_inds = np.insert(l_blinks[chunks_l], 0, l_blinks[0])
        # check for non-matchig lengths
        if len(l_inds) > len(r_inds):
            if max(l_inds) > max(r_inds) + 100:  # left with an extra led at the end
                l_inds = l_inds[:len(r_inds)]
            elif min(l_inds) < min(r_inds) - 100:  # left with extra led at the beginning
                l_inds = l_inds[1:]
        elif len(r_inds) > len(l_inds):
            if max(r_inds) > max(l_inds) + 100:
                r_inds = r_inds[:len(l_inds)]
            elif min(r_inds) < min(l_inds) - 100:
                r_inds = r_inds[1:]

        if verification_plots:
            # verify detection here:
            z_score_data_r = self.rolling_window_z_scores(r_vals, roll_w_size=1500)
            z_score_data_l = self.rolling_window_z_scores(l_vals, roll_w_size=1500)

            # Lazy import to avoid circular dependency
            from eye_tracking_system_tools.preprocessing import utility_functions as uf
            uf.bokeh_plotter([z_score_data_r, z_score_data_l],
                             label_list=['r_scores', 'l_scores'],
                             x_axis='Frame',
                             y_axis='brightness Z score',
                             peaks=[r_inds, l_inds], peaks_list=True)
        # I want to understand the drift between the two corrected l_ms vectors now -
        # if a frame appears in two l_ms values, take the larger one (a duplicated frame)
        l_frames = []
        r_frames = []
        l_ms = []
        r_ms = []
        l_blink_inds = []
        r_blink_inds = []
        # collect the l_ms list
        for i, (lb, rb) in enumerate(zip(l_inds, r_inds)):
            l_blink_row = self.left_eye_data.query('eye_frame == @lb')
            r_blink_row = self.right_eye_data.query('eye_frame == @rb')
            # check that both rows exist in the eye dataframes
            if r_blink_row.empty or l_blink_row.empty:
                print('missing frame at', i)
                continue
            l_blink_row = l_blink_row.iloc[-1][['eye_frame', 'ms_axis']]
            l_ms.append(l_blink_row['ms_axis'])
            l_frames.append(l_blink_row['eye_frame'])
            l_blink_inds.append(l_blink_row.name)
            r_blink_row = r_blink_row.iloc[-1][['eye_frame', 'ms_axis']]
            r_ms.append(r_blink_row['ms_axis'])
            r_frames.append(r_blink_row['eye_frame'])
            r_blink_inds.append(r_blink_row.name)

        # This bit creates a map of the necessary movements to each dataframe so that the sync will match
        # (for each blink)
        r_arr = np.array([r_frames, r_ms]).T
        l_arr = np.array([l_frames, l_ms]).T
        diff_arr = r_arr[:, 1] - l_arr[:, 1]
        diff_arr = (diff_arr // 17).astype(int)
        correction_order = []
        l_corrections_inds = []
        l_corrections_size = []
        r_corrections_inds = []
        r_corrections_size = []
        stable_ind_pairs = []
        for i, diff in enumerate(diff_arr):
            if diff > 0:  # L lagging
                l_corrections_inds.append(l_blink_inds[i])
                l_corrections_size.append(diff)
                correction_order.append('L')
            elif diff < 0:  # R lagging
                r_corrections_inds.append(r_blink_inds[i])
                r_corrections_size.append(np.abs(diff))
                correction_order.append('R')
            else:
                stable_ind_pairs.append([r_blink_inds[i], l_blink_inds[i]])
                correction_order.append('S')
        r_corrections = np.array([r_corrections_inds, r_corrections_size]).T
        l_corrections = np.array([l_corrections_inds, l_corrections_size]).T

        # This is the second try:
        l_df = self.left_eye_data.copy()
        r_df = self.right_eye_data.copy()
        print(len(l_df), len(r_df))
        current_l_correction = 0
        current_r_correction = 0
        print(len(r_corrections))
        print(len(l_corrections))
        # Initialize lists to track inserted rows
        inserted_rows_l = []
        removed_rows_l = []
        inserted_rows_r = []
        removed_rows_r = []
        for minute, df_to_correct in enumerate(correction_order):
            print(minute, df_to_correct)
            if df_to_correct == 'L':
                l_corr = l_corrections[current_l_correction]
                inserted_rows_l.append(l_corr)
                print(l_corr)
                for row in range(l_corr[1]):
                    l_df = self.duplicate_df_row_at_index(l_df, l_corr[0], correct_ms=True,
                                                          correct_oe_timestamps=True)
                    inserted_rows_l.append(l_corr[0])
                    try:
                        l_df = self.remove_df_row_at_index(l_df, l_corr[0] + 3534, correct_ms=True,
                                                           correct_oe_timestamps=True)
                    except IndexError or ValueError:
                        l_df = self.remove_df_row_at_index(l_df, l_df.index[-1])
                current_l_correction += 1
            elif df_to_correct == 'R':
                r_corr = r_corrections[current_r_correction]
                inserted_rows_r.append(r_corr)
                # print(r_corr)
                for row in range(r_corr[1]):

                    r_df = self.duplicate_df_row_at_index(r_df, r_corr[0], correct_ms=True)
                    try:
                        r_df = self.remove_df_row_at_index(r_df, r_corr[0] + 3534, correct_ms=True)
                    except IndexError or ValueError:
                        r_df = self.remove_df_row_at_index(r_df, r_df.index[-1], correct_ms=True)
                current_r_correction += 1
            else:
                continue

        return l_df.copy(), r_df.copy()

    @staticmethod
    def get_timestamp_diff(suspect_times, real_times):
        real_ts = []
        for i, t in enumerate(suspect_times):
            real_t = real_times[np.argmin(np.abs(real_times - t))]
            real_ts.append(real_t)
        return np.array([suspect_times, real_ts, suspect_times - real_ts]).T

    def correct_eye_sync_based_on_OE_LED_events(self):
        # get the brightness values of the frames for each eye
        try:
            r_vals = self.re_frame_val_list[0][1]
            l_vals = self.le_frame_val_list[0][1]
        except IndexError:
            r_vals = self.re_frame_val_list
            l_vals = self.le_frame_val_list

        # get the blink frames
        l_blinks = self.led_blink_frames_l
        r_blinks = self.led_blink_frames_r

        # find the beginning sample of the blink frames:
        chunks_r = np.insert(np.diff(r_blinks) > 10, 0, False)
        r_inds = np.insert(r_blinks[chunks_r], 0, r_blinks[0])
        chunks_l = np.insert(np.diff(l_blinks) > 10, 0, False)
        l_inds = np.insert(l_blinks[chunks_l], 0, l_blinks[0])

        # check for non-matchig lengths
        if len(l_inds) > len(r_inds):
            if max(l_inds) > max(r_inds) + 100:  # left with an extra led at the end
                print('hi')
                l_inds = l_inds[:len(r_inds)]
            elif min(l_inds) < min(r_inds) - 100:  # left with extra led at the beginning
                l_inds = l_inds[1:]
                print('hello')
        elif len(r_inds) > len(l_inds):
            if max(r_inds) > max(l_inds) + 100:
                print('hell')
                r_inds = r_inds[:len(l_inds)]
            elif min(r_inds) < min(l_inds) - 100:
                r_inds = r_inds[1:]
                print('helloya')

        l_df = self.left_eye_data.copy()
        r_df = self.right_eye_data.copy()
        l_frames = []
        r_frames = []
        l_ms = []
        r_ms = []
        l_blink_inds = []
        r_blink_inds = []

        for i, (lb, rb) in enumerate(zip(l_inds, r_inds)):
            l_blink_row = self.left_eye_data.query('eye_frame == @lb')
            r_blink_row = self.right_eye_data.query('eye_frame == @rb')
            # check that both rows exist in the eye dataframes
            if r_blink_row.empty or l_blink_row.empty:
                print('missing frame at', i)
                continue
            if len(r_blink_row) > 1 or len(l_blink_row) > 1:
                print('double row at', i)
            l_blink_row = l_blink_row.iloc[-1][['eye_frame', 'ms_axis']]
            l_ms.append(l_blink_row['ms_axis'])
            l_frames.append(l_blink_row['eye_frame'])
            l_blink_inds.append(l_blink_row.name)
            r_blink_row = r_blink_row.iloc[-1][['eye_frame', 'ms_axis']]
            r_ms.append(r_blink_row['ms_axis'])
            r_frames.append(r_blink_row['eye_frame'])
            r_blink_inds.append(r_blink_row.name)
        r_arr = np.array([r_frames, r_ms]).T
        l_arr = np.array([l_frames, l_ms]).T
        # This is where the led blink frames are found and a mean correction value is computed
        # get ms oe-based blink frames:
        oe_led_blinks = self.oe_events[['LED_driver']].query('LED_driver == LED_driver').values
        ms_timestamps = oe_led_blinks.T / 20
        ms_axis = self.left_eye_data.ms_axis.values
        ms_blink_frames = []
        # The timestamps now correspond with the real time axis and not the down-sampled arena frames time markers -
        # the following code corrects that and finds the closest frames
        for t in ms_timestamps[0]:
            ms_blink_frames.append(ms_axis[np.argmin(np.abs(ms_axis - t))])

        ms_blink_times = np.array(ms_blink_frames)

        l_timestamp_diff = self.get_timestamp_diff(l_arr[:, 1], ms_blink_times)
        r_timestamp_diff = self.get_timestamp_diff(r_arr[:, 1], ms_blink_times)

        # this computes how many 'frame steps' the dataframe needs to take to be synced
        oe_led_blink_correction = np.mean(l_timestamp_diff[1:-1, 2]) // 17

        # if the correction is positive -> the report is lagging behind real events and needs to move back in time
        # if negative -> the report is produced before actual frames are taken and needs to be pushed forward to sync

        # oe_lag correction - RUN ONLY ONCE!!!!
        df = self.left_eye_data.copy()
        df['OE_timestamp'] = df['OE_timestamp'] - oe_led_blink_correction * 17 * 20
        df['ms_axis'] = df['ms_axis'] - oe_led_blink_correction * 17
        oe_synced_left_eye_data = df  # this df should be corrected to OE events!

        df = self.right_eye_data.copy()
        df['OE_timestamp'] = df['OE_timestamp'] - oe_led_blink_correction * 17 * 20
        df['ms_axis'] = df['ms_axis'] - oe_led_blink_correction * 17
        oe_synced_right_eye_data = df  # this df should be corrected to OE events!
        print(f'The correction employed was {oe_led_blink_correction}, \n'
              f'check the output and overwirte the left/right eye data dfs when happy, then re-export')
        return oe_synced_left_eye_data, oe_synced_right_eye_data

    @staticmethod
    def get_maj_min_axes(df):
        """Set major/minor from canonical width/height (width = major).

        Falls back to max/min when a legacy row has height > width.
        """
        w = pd.to_numeric(df['width'], errors='coerce')
        h = pd.to_numeric(df['height'], errors='coerce')
        swap = h.notna() & w.notna() & (h > w)
        df['major_ax'] = np.where(swap, h, w)
        df['minor_ax'] = np.where(swap, w, h)

        nan_mask = df[['width', 'height']].isna().all(axis=1)
        df.loc[nan_mask, ['major_ax', 'minor_ax', 'ratio']] = np.nan

        df['ratio'] = df['major_ax'] / df['minor_ax']

        return df

    # ============================================================================
    # FINAL DATA EXPORT
    # ============================================================================
    # [USED IN SYNC PIPELINE] Creates left/right_eye_data for downstream analysis

    def create_eye_data(self):
        """
        Build standardized per-eye dataframes used downstream.

        This method:
          1) extracts a consistent subset of columns from the per-eye raw dataframes
          2) computes major/minor ellipse axes
          3) renames columns into a standardized schema and stores them as
             self.left_eye_data and self.right_eye_data
        """

        def _assert_cols(df, required, df_name):
            missing = [c for c in required if c not in df.columns]
            if missing:
                raise KeyError(
                    f"[create_eye_data] Missing columns in {df_name}: {missing}\n"
                    f"Available columns: {list(df.columns)}"
                )

        # ---------- Right eye ----------
        self.right_eye_data = self.re_df.copy()

        required_right = [
            "Arena_TTL", "R_eye_frame", "ms_axis",
            "center_x_corrected", "center_y_corrected",
            "phi", "width", "height"
        ]
        _assert_cols(self.right_eye_data, required_right, "re_df")

        self.right_eye_data = self.right_eye_data[required_right]
        self.right_eye_data = self.get_maj_min_axes(self.right_eye_data)

        # ---------- Left eye ----------
        self.left_eye_data = self.le_df.copy()

        required_left = [
            "Arena_TTL", "L_eye_frame", "ms_axis",
            "center_x_corrected", "center_y_corrected",
            "phi", "width", "height"
        ]
        _assert_cols(self.left_eye_data, required_left, "le_df")

        self.left_eye_data = self.left_eye_data[required_left]
        self.left_eye_data = self.get_maj_min_axes(self.left_eye_data)

        # ---------- Standardize column names ----------
        translation_dict = {
            "Arena_TTL": "OE_timestamp",
            "L_eye_frame": "eye_frame",
            "R_eye_frame": "eye_frame",
            "center_x_corrected": "center_x",
            "center_y_corrected": "center_y",
        }

        for df in [self.right_eye_data, self.left_eye_data]:
            df.rename(columns=translation_dict, inplace=True)

        from eye_tracking_system_tools.preprocessing.ellipse_geometry_meta import (
            write_ellipse_geometry_meta,
        )

        write_ellipse_geometry_meta(
            self.analysis_path,
            extra={
                "source": "create_eye_data",
                "block_num": getattr(self, "block_num", None),
                "animal_call": getattr(self, "animal_call", None),
            },
        )
        print("successfully created left/right_eye_data")

    def get_rotated_frame(self, frame_number, eye, xflip=True):
        """
        This is a method to get a rotated version of the frame for plotting and verification purpuses
        :param frame_number:
        :param eye:
        :return:
        """
        if eye == 'left':
            path_to_video = self.le_videos[0]
            rotation_matrix = self.left_rotation_matrix
        elif eye == 'right':
            path_to_video = self.re_videos[0]
            rotation_matrix = self.right_rotation_matrix
        else:
            print('eye can only be left or right')
            return

        # Read the video file
        cap = cv2.VideoCapture(path_to_video)

        # Check if the video file is opened successfully
        if not cap.isOpened():
            print("Error: Unable to open video file.")
            return None

        # Set the frame position
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        # Read the frame
        ret, frame = cap.read()

        # Check if the frame is read successfully
        if not ret:
            print(f"Error: Unable to read frame {frame_number}.")
            cap.release()
            return None

        # horizontally flip frame if applicable:
        if xflip:
            frame = cv2.flip(frame, 1)
        if rotation_matrix is not None:
            rotated_frame = cv2.warpAffine(frame, rotation_matrix, (frame.shape[1], frame.shape[0]))
        else:
            print('did not use a rotation matrix')
            rotated_frame = frame
        return rotated_frame

    def get_best_reference(self, eye):
        if eye == 'left':
            df = self.left_eye_data
        elif eye == 'right':
            df = self.right_eye_data
        else:
            print('Eye not recognized, try left/right')
            return
        s = df.major_ax / df.minor_ax
        anchor_ind = np.argmin(np.abs(s - 1))  # find the index of the value closest to 1
        roundest_frame_num = df['eye_frame'].iloc[anchor_ind]
        frame = self.get_rotated_frame(roundest_frame_num, eye)
        minimal_ratio = df.iloc[anchor_ind].ratio
        reference_x = df.center_x.iloc[anchor_ind]
        reference_y = df.center_y.iloc[anchor_ind]
        # plot with scatter for best reference verification:
        fig, axs = plt.subplots(1, 1, figsize=(15, 10))

        # Scatter plot with points colored by the 'ratio' column
        sc = axs.scatter(df.center_x, df.center_y, c=df.ratio, cmap='jet', alpha=0.2)
        axs.scatter(reference_x, reference_y, c='purple', alpha=1, s=40)

        # Add color bar to the plot with enlarged font size
        cbar = plt.colorbar(sc, ax=axs)
        cbar.ax.tick_params(labelsize=14)  # Adjust font size of tick labels
        cbar.set_label('Ratio', fontsize=16)  # Adjust font size of color bar label

        # Adjust font size of axis labels
        axs.set_xlabel('Center X', fontsize=14)
        axs.set_ylabel('Center Y', fontsize=14)
        axs.vlines(320, 240 - 20, 240 + 20)
        axs.hlines(240, 320 - 20, 320 + 20)
        axs.axis('equal')
        axs.imshow(frame, origin='lower', cmap='gray')
        plt.show()
        print(f'The reference point returned for this video is: X = {reference_x}, Y = {reference_y}')
        if eye == 'left':
            self.kerr_ref_l_x = reference_x
            self.kerr_ref_l_y = reference_y
        elif eye == 'right':
            self.kerr_ref_r_x = reference_x
            self.kerr_ref_r_y = reference_y
        return reference_x, reference_y

    def load_best_reference(self, ref_file_path):
        try:
            ref_points = pd.read_csv(ref_file_path)
            l_ref_row = ref_points[
                (ref_points.eye == 'L') & (ref_points.animal == int(self.animal_call.replace('PV_', ''))) & (
                        ref_points.block == int(self.block_num))]
            self.kerr_ref_l_x, self.kerr_ref_l_y = l_ref_row.x0.iloc[0], l_ref_row.y0.iloc[0]

            r_ref_row = ref_points[
                (ref_points.eye == 'R') & (ref_points.animal == int(self.animal_call.replace('PV_', ''))) & (
                        ref_points.block == int(self.block_num))]
            self.kerr_ref_r_x, self.kerr_ref_r_y = r_ref_row.x0.iloc[0], r_ref_row.y0.iloc[0]
            print('found reference file and loaded points', self.kerr_ref_l_x, self.kerr_ref_l_y, self.kerr_ref_r_x,
                  self.kerr_ref_r_y)
        except FileNotFoundError:
            print(f'no reference file at {ref_file_path}')

    @staticmethod
    def kerr(df, aEC=np.nan, bEC=np.nan):
        if aEC != aEC:
            print('problem with reference, call the function only with reference point (xy)')
            return

        theta_values = np.full(len(df), np.nan)  # Initialize theta column with NaNs
        phi_values = np.full(len(df), np.nan)  # Initialize phi column with NaNs
        r_values = np.full(len(df), np.nan)  # Initialize r column with NaNs

        # Convert columns to NumPy arrays for faster access
        hw_values = df['ratio2'].values
        aPC_values = df['center_x'].values
        bPC_values = df['center_y'].values

        # Mask for valid `hw` values (to ignore NaNs)
        valid_mask = ~np.isnan(hw_values)

        # Vectorized computation for `top` and `bot`
        sqrt_component = np.sqrt(1 - hw_values[valid_mask] ** 2)
        distances = np.sqrt((aPC_values[valid_mask] - aEC) ** 2 + (bPC_values[valid_mask] - bEC) ** 2)

        top_values = sqrt_component * distances
        bot_values = (1 - hw_values[valid_mask] ** 2)

        top = np.sum(top_values)
        bot = np.sum(bot_values)

        f_z = top / bot

        # Compute `r` for all rows where `major_ax` is valid
        valid_major_ax = ~np.isnan(df['major_ax'].values)
        max_axes = np.maximum(df['major_ax'].values, df['minor_ax'].values)
        r_values[valid_major_ax] = (2 * max_axes[valid_major_ax]) / f_z

        # Compute `theta` and `phi` in a vectorized way
        valid_positions = ~np.isnan(aPC_values) & ~np.isnan(bPC_values)

        # p1 = (aPC_values[valid_positions] - aEC)
        # p = p1/f_z
        comp_p = np.arcsin((aPC_values[valid_positions] - aEC) / f_z)

        # t1 = (bPC_values[valid_positions] - bEC)
        # t2 =  (np.cos(comp_p) * f_z)
        # t = t1/t2
        comp_t = np.arcsin((bPC_values[valid_positions] - bEC) / (np.cos(comp_p) * f_z))

        theta_values[valid_positions] = np.degrees(comp_t)
        phi_values[valid_positions] = np.degrees(comp_p)

        # Create output DataFrame
        output_df = pd.DataFrame({'r': r_values, 'theta': theta_values, 'phi': phi_values}, index=df.index)
        output_df = pd.concat([df[['OE_timestamp', 'eye_frame', 'ms_axis']], output_df], axis=1)
        return f_z, output_df  # , valid_mask, valid_major_ax, valid_positions

    def calculate_kerr_angles(self, name_tag='default'):
        if self.kerr_ref_l_x is None and self.kerr_ref_r_x is None:
            print('no references for the kerr calculation, run load / get_best_reference and try again')
            return

        time = datetime.datetime.now()
        print(f'working on Block {self.block_num}')
        print('Left eye')

        l_df = self.left_eye_data
        l_df['ratio2'] = l_df.minor_ax / l_df.major_ax
        l_df['phi_ellipse'] = l_df.phi

        f_z, output_df_l = self.kerr(l_df, aEC=self.kerr_ref_l_x, bEC=self.kerr_ref_l_y)

        print('Left eye')

        r_df = self.right_eye_data
        r_df['ratio2'] = r_df.minor_ax / r_df.major_ax
        r_df['phi_ellipse'] = r_df.phi

        f_z, output_df_r = self.kerr(r_df, aEC=self.kerr_ref_r_x, bEC=self.kerr_ref_r_y)

        self.right_eye_kerr_angles = output_df_r
        self.left_eye_kerr_angles = output_df_l
        self.left_eye_kerr_angles.to_csv(self.analysis_path / f'left_kerr_angle_{name_tag}.csv')
        self.right_eye_kerr_angles.to_csv(self.analysis_path / f'right_kerr_angle_{name_tag}.csv')
        print(f'finished successfully and saved to {self.analysis_path} with tag= {name_tag}')

    @staticmethod
    def _apply_bilinear_grid_remap(
        phi: np.ndarray,
        theta: np.ndarray,
        phi_edges: np.ndarray,
        theta_edges: np.ndarray,
        dphi_grid: np.ndarray,
        dtheta_grid: np.ndarray,
        *,
        fill_value: float = np.nan,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Bilinear interpolation of a (phi,theta)->(dphi,dtheta) grid.

        Correction convention: corrected = observed + delta.
        """
        phi = np.asarray(phi, dtype=float)
        theta = np.asarray(theta, dtype=float)
        if phi.shape != theta.shape:
            raise ValueError("phi and theta must have the same shape")

        phi_edges = np.asarray(phi_edges, dtype=float)
        theta_edges = np.asarray(theta_edges, dtype=float)
        dphi_grid = np.asarray(dphi_grid, dtype=float)
        dtheta_grid = np.asarray(dtheta_grid, dtype=float)

        nphi = phi_edges.size - 1
        ntheta = theta_edges.size - 1
        if dphi_grid.shape != (nphi, ntheta) or dtheta_grid.shape != (nphi, ntheta):
            raise ValueError(
                "Grid shape mismatch: expected "
                f"({nphi},{ntheta}) but got dphi={dphi_grid.shape}, dtheta={dtheta_grid.shape}"
            )

        # Lower-left cell indices
        i = np.searchsorted(phi_edges, phi, side="right") - 1
        j = np.searchsorted(theta_edges, theta, side="right") - 1

        valid = (
            (i >= 0)
            & (j >= 0)
            & (i < nphi - 1)
            & (j < ntheta - 1)
            & np.isfinite(phi)
            & np.isfinite(theta)
        )

        phi_corr = np.full(phi.shape, fill_value, dtype=float)
        theta_corr = np.full(theta.shape, fill_value, dtype=float)
        if not np.any(valid):
            return phi_corr, theta_corr

        i0 = i[valid]
        j0 = j[valid]
        i1 = i0 + 1
        j1 = j0 + 1

        x0 = phi_edges[i0]
        x1 = phi_edges[i1]
        y0 = theta_edges[j0]
        y1 = theta_edges[j1]

        tx = (phi[valid] - x0) / (x1 - x0)
        ty = (theta[valid] - y0) / (y1 - y0)

        def _interp(grid: np.ndarray) -> np.ndarray:
            g00 = grid[i0, j0]
            g10 = grid[i1, j0]
            g01 = grid[i0, j1]
            g11 = grid[i1, j1]
            bad = ~(np.isfinite(g00) & np.isfinite(g10) & np.isfinite(g01) & np.isfinite(g11))
            out = (
                (1 - tx) * (1 - ty) * g00
                + tx * (1 - ty) * g10
                + (1 - tx) * ty * g01
                + tx * ty * g11
            )
            out[bad] = np.nan
            return out

        dphi = _interp(dphi_grid)
        dtheta = _interp(dtheta_grid)

        phi_corr[valid] = phi[valid] + dphi
        theta_corr[valid] = theta[valid] + dtheta
        return phi_corr, theta_corr

    def apply_kerr_grid_remap_from_npz(
        self,
        npz_path: str | Path,
        *,
        phi_col: str = "k_phi",
        theta_col: str = "k_theta",
        store_loaded_attr: str = "kerr_grid_remap",
    ) -> None:
        """
        Load a remap grid exported from the simulation notebook and apply to this block's eye data.

        Expects an `.npz` containing at least:
        - phi_edges
        - theta_edges
        - dphi_grid
        - dtheta_grid

        The correction convention must match the notebook export:
            corrected = observed + delta

        The same `phi_col`/`theta_col` naming is assumed for both eyes (the pipeline standard).
        Output columns are created by appending '_corr' to the input names, e.g.:
            k_phi   -> k_phi_corr
            k_theta -> k_theta_corr
        """
        npz_path = Path(npz_path)
        if not npz_path.exists():
            raise FileNotFoundError(f"Remap file not found: {npz_path}")

        data = np.load(npz_path, allow_pickle=True)
        phi_edges = data["phi_edges"]
        theta_edges = data["theta_edges"]
        dphi_grid = data["dphi_grid"]
        dtheta_grid = data["dtheta_grid"]

        # Store for debugging/reuse
        setattr(
            self,
            store_loaded_attr,
            {
                "path": str(npz_path),
                "phi_edges": phi_edges,
                "theta_edges": theta_edges,
                "dphi_grid": dphi_grid,
                "dtheta_grid": dtheta_grid,
                "meta": data["meta"] if "meta" in data.files else None,
            },
        )

        def _apply_to_df(df: pd.DataFrame, out_phi: str, out_th: str) -> pd.DataFrame:
            if df is None:
                return df
            if phi_col not in df.columns or theta_col not in df.columns:
                raise KeyError(f"Expected columns {phi_col!r}, {theta_col!r} in eye dataframe.")
            phi = pd.to_numeric(df[phi_col], errors="coerce").to_numpy(dtype=float)
            th = pd.to_numeric(df[theta_col], errors="coerce").to_numpy(dtype=float)
            phi_c, th_c = self._apply_bilinear_grid_remap(phi, th, phi_edges, theta_edges, dphi_grid, dtheta_grid)
            out = df.copy()
            out[out_phi] = phi_c
            out[out_th] = th_c
            return out

        out_phi_col = f"{phi_col}_corr"
        out_theta_col = f"{theta_col}_corr"

        if getattr(self, "left_eye_data", None) is not None:
            self.left_eye_data = _apply_to_df(self.left_eye_data, out_phi_col, out_theta_col)

        if getattr(self, "right_eye_data", None) is not None:
            self.right_eye_data = _apply_to_df(self.right_eye_data, out_phi_col, out_theta_col)

    def pupil_speed_calc(self):

        """This function creates a per-frame-velocity vector and
        appends it to the r/l eye dataframes for saccade analysis"""

        lx = self.le_df.center_x.fillna(np.nan).values
        ly = self.le_df.center_y.fillna(np.nan).values
        rx = self.re_df.center_x.fillna(np.nan).values
        ry = self.re_df.center_y.fillna(np.nan).values
        diff_dict = {
            'lx': np.diff(lx, prepend=1).astype(float),
            'ly': np.diff(ly, prepend=1).astype(float),
            'rx': np.diff(rx, prepend=1).astype(float),
            'ry': np.diff(ry, prepend=1).astype(float),
        }
        self.l_e_speed = np.sqrt((diff_dict['lx'] ** 2) + (diff_dict['ly'] ** 2))
        self.le_df['velocity'] = self.l_e_speed
        self.r_e_speed = np.sqrt((diff_dict['rx'] ** 2) + (diff_dict['ry'] ** 2))
        self.re_df['velocity'] = self.r_e_speed

    def plot_speed_graph(self):
        b_fig = figure(title='pupil speed graphs',
                       x_axis_label='ms',
                       y_axis_label='euclidean speed',
                       width=1500,
                       height=700)
        x_axis = (self.final_sync_df['Arena_TTL'].values -
                  self.final_sync_df['Arena_TTL'].values[0]) / (self.sample_rate / 1000)
        b_fig.line(x_axis,
                   self.l_e_speed,
                   legend_label='Left eye speed',
                   line_width=1.5,
                   line_color='blue')
        b_fig.line(x_axis,
                   self.r_e_speed * -1,
                   legend_label='inverse right eye speed',
                   line_width=1.5,
                   line_color='red')
        show(b_fig)

    def get_zeroth_sample_number(self):
        """
        Open-ephys recordings write events from an imaginary zeroth timestamp a few seconds before sample recording
        actually starts. This creates a lag between the file's internal timestamps as saved in the timestamps stream of
        different continuous channels and the count-based timestamps paradigm of the matlab code from EvolutionaryNeuralCoding/generalAnalysis.
        To correct this, we need to take the first sample number of this recording and subtract it from all
        timestamps-based synchronization (primarily events) so that everything can live on a ms timebase counted from
        sample#0
        :return:
        """

        print(f'retrieving zertoh sample number for block {self.block_num}')

        # first, try and get the sample_num from a pre-performed step:
        if self.oe_rec is not None:
            # if access to the recording metadata exists calculate the zeroth lag with the sample_rate
            # round, never truncate: globalStartTime_ms is sample/fs*1000 in floating point, and
            # converting back can land just below the whole number (int() would then be one short)
            self.zeroth_sample_number = int(np.rint(self.oe_rec.globalStartTime_ms * (self.sample_rate / 1000)))

        elif (self.analysis_path / 'zeroth_sample_num.csv').exists():
            df = pd.read_csv(self.analysis_path / 'zeroth_sample_num.csv')
            self.zeroth_sample_number = df['zeroth_sample_num'][0]
            print('read zeroth sample number from .csv file')
            del df
            return

        else:
            print('Never been done, opening OE data recording the long way to get it...')
            # open the OE datafile to get the number of the first recorded sample:
            session = oea.Session(str(self.oe_path.parent))
            zeroth_sample_num = [session.recordnodes[0].recordings[0].continuous[0].sample_numbers[0]]
            self.zeroth_sample_number = zeroth_sample_num[0]

            # get rid of the RAM overhead
            del session
        print('got it!')

    def block_get_lizard_movement(self):
        # collect accelerometer data from matlab created liMov.mat files
        # path definition
        p = self.oe_path / 'analysis'
        analysis_list = os.listdir(p)
        correct_analysis = [i for i in analysis_list if self.animal_call in i][0]
        p = p / str(correct_analysis)
        mat_path = p / 'lizMov.mat'
        print(f'path to mat file is {mat_path}')
        # read mat file
        try:
            mat_data = h5py.File(str(mat_path), 'r')
            mat_dict = {'t_mov_ms': mat_data['t_mov_ms'][:],
                        'movAll': mat_data['movAll'][:],
                        't_static_ms': mat_data['t_static_ms'],
                        'staticAll': mat_data['staticAll'],
                        'angles': mat_data['angles']}

            acc_df = pd.DataFrame(data=np.array([mat_dict['t_mov_ms'][:, 0], mat_dict['movAll'][:, 0]]).T,
                                  columns=['t_mov_ms', 'movAll'])
            mat_data.close()
            self.liz_mov_df = acc_df
            print(f'liz_mov_df created for {self}')
        except FileNotFoundError:
            print('mat file does not exist - run the matlab getLizMovement function')

    def block_compute_lizard_movement(
        self,
        *,
        overwrite: bool = False,
        calibration=None,
        params=None,
    ):
        """Compute and save ``lizMov.mat`` from OE accelerometer data (Python pipeline)."""
        from eye_tracking_system_tools.preprocessing.lizard_movement import (
            compute_and_save_lizard_movement,
        )

        return compute_and_save_lizard_movement(
            self,
            overwrite=overwrite,
            params=params,
            calibration=calibration,
        )

    def apply_missing_frame_correction(
        self,
        eye: str,
        at_arena_frame: int | None = None,
        at_arena_t_ms: float | None = None,
        n_frames: int = 1,
        direction: str = "add",
        inplace: bool = True,
        log: bool = True,
    ):
        """Correct *cumulative* drift caused by a dropped/extra video frame.

        This is a *mapping-level* fix that operates on ``self.final_sync_df`` (or ``self.sync_df``)
        by inserting a conceptual missing frame at a chosen point and shifting subsequent frame
        indices from that point onward.

        Use-case
        --------
        If one eye camera dropped a frame mid-recording, the arena↔eye alignment can look good up
        to that moment and then exhibit a constant one-frame offset thereafter. A practical fix is
        to mark the first frame where the mismatch starts and:

        - set the mapped eye frame to NA at that moment ("missing frame"), and
        - shift all *subsequent* mapped eye-frame indices by ±n_frames.

        Parameters
        ----------
        eye:
            Which stream to correct. Accepts 'L', 'R', 'left', 'right' (case-insensitive).
        at_arena_frame:
            Arena frame number at which the drift begins (preferred). We search for a column
            named 'Arena_frame' (legacy) or fall back to using the dataframe index.
        at_arena_t_ms:
            Alternative to ``at_arena_frame``: arena time (ms) at which drift begins. We search
            for a column named 'Arena_TTL' (legacy) or 't_ms'/'time_ms' if present.
        n_frames:
            Number of frames to insert/remove (usually 1).
        direction:
            'add' (default) to *insert* missing frames (shift subsequent indices forward),
            or 'remove' to compensate for an extra/duplicated frame (shift backward).
        inplace:
            If True, modify the stored dataframe in-place and return it. If False, return a copy.
        log:
            If True, append an entry to ``self.sync_corrections_log`` (created if missing).

        Returns
        -------
        pd.DataFrame
            The corrected synchronization dataframe.

        Notes
        -----
        - This does not modify any raw video files; it only changes the mapping used for
          downstream playback/analysis.
        - Expected legacy columns are: 'Arena_frame', 'Arena_TTL', 'L_eye_frame', 'R_eye_frame'.
        """
        import numpy as np
        import pandas as pd

        # -----------------
        # 0) pick dataframe
        # -----------------
        df = None
        if hasattr(self, "final_sync_df") and getattr(self, "final_sync_df") is not None:
            df = getattr(self, "final_sync_df")
        elif hasattr(self, "sync_df") and getattr(self, "sync_df") is not None:
            df = getattr(self, "sync_df")
        else:
            raise AttributeError("No sync dataframe found (expected self.final_sync_df or self.sync_df).")

        if not inplace:
            df = df.copy()

        eye_key = eye.strip().lower()
        if eye_key in {"l", "left"}:
            frame_col_candidates = ["L_eye_frame", "left_eye_frame", "L_frame", "left_frame"]
        elif eye_key in {"r", "right"}:
            frame_col_candidates = ["R_eye_frame", "right_eye_frame", "R_frame", "right_frame"]
        else:
            raise ValueError(f"eye must be 'L'/'R' or 'left'/'right' (got {eye!r}).")

        frame_col = next((c for c in frame_col_candidates if c in df.columns), None)
        if frame_col is None:
            raise KeyError(f"Could not find eye frame column for eye={eye!r}. Tried: {frame_col_candidates}")

        # -----------------
        # 1) locate row
        # -----------------
        row_pos = None  # integer position in df (0..len-1)
        if at_arena_frame is not None:
            if "Arena_frame" in df.columns:
                hits = np.flatnonzero(df["Arena_frame"].to_numpy() == at_arena_frame)
                if hits.size == 0:
                    raise ValueError(f"Arena_frame={at_arena_frame} not found in dataframe.")
                row_pos = int(hits[0])
            else:
                # fallback: treat at_arena_frame as positional index or actual index value
                if at_arena_frame in df.index:
                    row_pos = int(np.flatnonzero(df.index.to_numpy() == at_arena_frame)[0])
                else:
                    # interpret as positional
                    if at_arena_frame < 0 or at_arena_frame >= len(df):
                        raise ValueError(f"at_arena_frame={at_arena_frame} out of range for df length {len(df)}")
                    row_pos = int(at_arena_frame)
        elif at_arena_t_ms is not None:
            time_col = None
            for c in ["Arena_TTL", "t_ms", "time_ms", "arena_t_ms"]:
                if c in df.columns:
                    time_col = c
                    break
            if time_col is None:
                raise KeyError("No arena-time column found (tried Arena_TTL/t_ms/time_ms/arena_t_ms).")

            t = df[time_col].to_numpy(dtype=float)
            if not np.isfinite(at_arena_t_ms):
                raise ValueError("at_arena_t_ms must be finite.")
            row_pos = int(np.nanargmin(np.abs(t - float(at_arena_t_ms))))
        else:
            raise ValueError("Provide at_arena_frame or at_arena_t_ms.")

        # -----------------
        # 2) apply shift
        # -----------------
        if n_frames < 1:
            raise ValueError("n_frames must be >= 1")

        d = direction.strip().lower()
        # If a frame is missing in the *video file*, then from this time onward the file indices are
        # one step *ahead* (the file is shorter). To "insert" a conceptual missing frame, we set NA
        # at the insertion point and shift subsequent file indices BACK (negative).
        if d in {"add", "+", "plus", "insert"}:
            sign = -1
        elif d in {"remove", "-", "minus", "delete"}:
            sign = +1
        else:
            raise ValueError("direction must be 'add'/'insert' or 'remove'/'delete'.")

        # Convert to nullable int so we can insert NA cleanly.
        df[frame_col] = pd.array(df[frame_col], dtype="Int64")

        # set NA at the insertion row (represents the missing/extra frame location)
        df.iloc[row_pos, df.columns.get_loc(frame_col)] = pd.NA

        # shift subsequent rows
        if row_pos + 1 < len(df):
            sub = df.iloc[row_pos + 1 :][frame_col].astype("Int64")
            # Only shift finite indices
            sub_mask = sub.notna()
            sub_vals = sub.copy()
            sub_vals[sub_mask] = (sub[sub_mask].astype(int) + sign * int(n_frames)).astype("Int64")
            df.loc[df.index[row_pos + 1 :], frame_col] = sub_vals

        # -----------------
        # 3) log
        # -----------------
        if log:
            entry = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "type": "missing_frame_correction",
                "eye": eye_key,
                "frame_col": frame_col,
                "at_row_pos": row_pos,
                "at_arena_frame": int(at_arena_frame) if at_arena_frame is not None else None,
                "at_arena_t_ms": float(at_arena_t_ms) if at_arena_t_ms is not None else None,
                "n_frames": int(n_frames),
                "direction": "add" if sign == 1 else "remove",
            }
            if not hasattr(self, "sync_corrections_log") or getattr(self, "sync_corrections_log") is None:
                self.sync_corrections_log = []
            self.sync_corrections_log.append(entry)

        # write back
        if inplace:
            if hasattr(self, "final_sync_df") and getattr(self, "final_sync_df") is not None:
                self.final_sync_df = df
            else:
                self.sync_df = df
        return df

        return
