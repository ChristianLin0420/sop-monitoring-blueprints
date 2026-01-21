######################################################################################################
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
######################################################################################################


import argparse
import copy
import glob
import os
import random
import shutil
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import cpu_count
from pathlib import Path

import cv2
from moviepy.editor import VideoFileClip, concatenate_videoclips

from .cfg.mcq import QUESTION_TEMPLATE, QUESTION_TEMPLATE_CONCURRENT
from .utils import const
from .utils.annotation_template import dynamic_meta, llava_video
from .utils.helper import (
    clean_sentence,
    create_dir,
    dump_json,
    read_json,
    read_txt,
    str2bool,
    unpack_annotation,
    write_txt,
)
from .utils.logger import logging


def prepare_sample_qas(action_json):
    all_actions = read_json(action_json)[const.ACTION_JSON_KEY]
    config_root = os.path.join(str(Path(action_json).parent), const.MCQ)
    create_dir(config_root)

    choices = ""

    for i, cur_action in enumerate(all_actions, 1):
        cleaned_action = clean_sentence(cur_action)
        cleaned_action = f"({i}) " + cleaned_action

        choices += cleaned_action

        if not i == len(all_actions):
            choices += const.LINE_BREAK

    choices = choices.strip()
    
    # Unified question format for both single-operator and two-operator modes
    # Focus: recognize which actions are present (not temporal order)
    question = (
        QUESTION_TEMPLATE.replace(const.STEP_TOKEN, f"{len(all_actions)}")
        + choices
    )

    logging.info(f"Create MCQ config question: {const.QUESTION}.txt\n{question}")
    write_txt(os.path.join(config_root, const.QUESTION + ".txt"), question)

    logging.info(f"Create MCQ config choices: {const.CHOICES}.txt\n{choices}")
    write_txt(os.path.join(config_root, const.CHOICES + ".txt"), choices)

    return config_root


def assemble_anns(index, video_name, min_frames, max_frames, frame_cnts, frames_upperbound, dynamic_sample, args, is_concurrent=False):
    """Assemble annotation for MCQ format.
    
    Args:
        index: List of action indices (1-based)
        video_name: Name of the video file
        min_frames, max_frames, frame_cnts, frames_upperbound, dynamic_sample: Frame sampling params
        args: Arguments containing choices and prompts
        is_concurrent: Legacy parameter, no longer affects output format
    """
    if frames_upperbound > 0:
        max_frames = frames_upperbound // len(frame_cnts)

    smallest_frame_cnts = min(frame_cnts)
    selected_choices = [args.choices[i - 1] for i in index]
    
    # UNIFIED FORMAT: Just list actions present in the video
    # Same format for single, sequential merged, and concurrent videos
    # No "then", no "AND" - just space-separated action choices
    gpt = " ".join(selected_choices)

    # assemble output qa label
    qa_label = copy.deepcopy(llava_video)
    qa_label[const.CONV][0][const.VALUE] = args.human_prompts
    qa_label[const.CONV][1][const.VALUE] = gpt
    qa_label[const.VIDEO] = f"videos/{video_name}"

    if dynamic_sample:
        # append dynamic sample metadata
        qa_meta = copy.deepcopy(dynamic_meta)
        qa_meta[const.FRAME_COUNTS] = frame_cnts
        qa_meta[const.MIN_FRAMES] = int(min(smallest_frame_cnts, min_frames))
        qa_meta[const.MAX_FRAMES] = int(min(smallest_frame_cnts, max_frames))
        qa_meta[const.DYNAMIC_SAMPLE] = dynamic_sample
        qa_label[const.META] = qa_meta

    return qa_label


def _get_timeline_index(video_path):
    """Extract timeline index from video filename.
    
    Format: <action>_<video_name>_<dup>_<timeline_index>.<ext>
    Example: 01_video_1_2.mp4 -> timeline_index = 2
    """
    return int(os.path.basename(video_path).split(".")[-2].split("_")[-1])


def _get_action_part(video_path):
    """Extract action part from video filename.
    
    Returns the raw action string (e.g., "01" or "01-03" for concurrent).
    """
    return os.path.basename(video_path).split(const.VIDEO_ACTION_SEP)[0]


def _get_action_indices(video_path):
    """Extract all action indices from video filename.
    
    For single action: "01_video.mp4" -> [1]
    For concurrent: "01-03_video.mp4" -> [1, 3]
    """
    action_part = _get_action_part(video_path)
    if "-" in action_part:
        return [int(a) for a in action_part.split("-")]
    else:
        return [int(action_part)]


def _is_concurrent(video_path):
    """Check if video represents concurrent actions."""
    return "-" in _get_action_part(video_path)


def _format_action_for_merge(video_path):
    """Format action part for merged filename.
    
    Single action: "01_video.mp4" -> "1"
    Concurrent: "01-03_video.mp4" -> "(1-3)"
    """
    action_part = _get_action_part(video_path)
    if "-" in action_part:
        # Concurrent action - wrap in parentheses
        indices = [int(a) for a in action_part.split("-")]
        return "(" + "-".join(map(str, indices)) + ")"
    else:
        return str(int(action_part))


def trunk_merging(
    video_root,
    video,
    video_ext,
    max_length,
    output_root,
    min_frames,
    max_frames,
    frames_upperbound,
    dynamic_sample,
    args,
):
    random.seed(os.getpid())

    anns = []

    # sort by the name.split(".")[-2].split("_")[-1], which is the timeline index
    # video file naming convention: <action_number>_<video_name>_<duplication_cnt>_<timeline_index>.<video_ext>
    # For concurrent actions: <action1>-<action2>_<video_name>_<duplication_cnt>_<timeline_index>.<video_ext>
    all_videos = sorted(
        glob.glob(os.path.join(video_root, f"{video}/*.{video_ext}")),
        key=lambda x: int(os.path.basename(x).split(".")[-2].split("_")[-1]),
    )
    
    # Filter out excluded actions
    filtered_videos = []
    for vid in all_videos:
        action_indices = _get_action_indices(vid)
        if not any(idx in args.exclude_actions for idx in action_indices):
            filtered_videos.append(vid)
    
    seen = {}

    video_basename = f"{video}.{video_ext}"
    video_out_root = os.path.join(output_root, video)
    create_dir(video_out_root)

    # Process sequential merge chunks (ALL videos including concurrent ones)
    # IMPORTANT: Only merge videos that are TEMPORALLY CONSECUTIVE in the original timeline
    for i, cur_video in enumerate(filtered_videos):
        for chunk_len in range(2, max_length + 1):
            if i + chunk_len > len(filtered_videos):
                # break if the end_idx exceed the last action
                break

            video_files = filtered_videos[i : i + chunk_len]
            
            # CHECK: Verify videos are temporally consecutive in original timeline
            # This prevents merging non-adjacent chunks (e.g., chunk2 + chunk5) which causes video jumps
            timeline_indices = [_get_timeline_index(v) for v in video_files]
            is_consecutive = all(
                timeline_indices[j] + 1 == timeline_indices[j + 1]
                for j in range(len(timeline_indices) - 1)
            )
            
            if not is_consecutive:
                # Skip merging non-consecutive chunks to avoid video jumps
                logging.info(f"Skipping non-consecutive merge: timeline indices {timeline_indices}")
                continue
            
            # Build prefix using proper formatting:
            # - Single action: "1"
            # - Concurrent action: "(1-3)"
            # - Merged: "1-(1-3)" or "(1-3)-2" or "(1-3)-(2-4)"
            prefix_parts = [_format_action_for_merge(v) for v in video_files]
            prefix = "-".join(prefix_parts)
            
            # Collect all action indices for annotation
            all_action_indices = []
            for v in video_files:
                all_action_indices.extend(_get_action_indices(v))
            # Remove duplicates but preserve order for annotation
            unique_indices = list(dict.fromkeys(all_action_indices))
            
            # Skip if already processed (avoid duplicates)
            if prefix in seen:
                continue

            frame_cnts = [int(cv2.VideoCapture(v).get(cv2.CAP_PROP_FRAME_COUNT)) for v in video_files]
            clips = [VideoFileClip(v) for v in video_files]
            final_clip = concatenate_videoclips(clips, method="compose")
            final_clip.write_videofile(os.path.join(video_out_root, f"{prefix}_{video_basename}"), logger=None, verbose=False)

            # generate labels using all unique action indices
            anns.append(
                assemble_anns(
                    unique_indices,
                    f"{prefix}_{video_basename}",
                    min_frames,
                    max_frames,
                    frame_cnts,
                    frames_upperbound,
                    dynamic_sample,
                    args,
                )
            )
            seen[prefix] = True
            logging.info(f"Merged: {prefix}_{video_basename} with actions {unique_indices}")

    # Process ALL videos as standalone entries (both single and concurrent)
    for vid in filtered_videos:
        video_basename_local = os.path.basename(vid)
        action_indices = _get_action_indices(vid)
        
        if _is_concurrent(vid):
            logging.info(f"Processing concurrent action video: {video_basename_local}, actions: {action_indices}")

        shutil.copyfile(vid, os.path.join(video_out_root, video_basename_local))
        cur_frame_cnt = cv2.VideoCapture(vid).get(cv2.CAP_PROP_FRAME_COUNT)
        anns.append(
            assemble_anns(
                action_indices,
                video_basename_local,
                min_frames,
                max_frames,
                [cur_frame_cnt],
                frames_upperbound,
                dynamic_sample,
                args,
            )
        )

    logging.info(f"PID: {os.getpid()}")
    logging.info(f"Seen: {seen}")
    logging.info(f"Total videos processed: {len(filtered_videos)}")
    return anns


def process_video(args_tuple):
    (
        video_root,
        video,
        video_ext,
        max_length,
        output_root,
        min_frames,
        max_frames,
        frames_upperbound,
        dynamic_sample,
        args,
    ) = args_tuple
    return trunk_merging(
        video_root,
        video,
        video_ext,
        max_length,
        output_root,
        min_frames,
        max_frames,
        frames_upperbound,
        dynamic_sample,
        args,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-root", type=str, default="", help="root path for storing question.txt and choices.txt"
    )
    parser.add_argument("--action-json", type=str, default="", help="action json file from labelling tool")
    parser.add_argument("--video-root", type=str, required=True, help="video root path")
    parser.add_argument(
        "--exclude-action", type=str, default="", help="actions to exclude from sequential actions chunks"
    )
    parser.add_argument("--ext", type=str, default="mp4", help="video extension format")
    parser.add_argument("--max-chunk-len", type=int, default=4, help="maximum of actions in a chunk")
    parser.add_argument("--output-root", type=str, required=True, help="output root for storing json file")
    parser.add_argument("--output-name", type=str, help="file name to be saved")
    parser.add_argument("--min_frames", type=int, default=2, help="minimum frame for dyanmic sample metadata")
    parser.add_argument("--max_frames", type=int, default=3, help="maximum frame for dynamic sample metadata")
    parser.add_argument(
        "--frames_upperbound",
        type=int,
        default=-1,
        help="maximum number of frames can be sampled. If provided, max_frames would be override by frames_upperbound // num_chunks",
    )
    parser.add_argument("--dynamic_sample", type=str2bool, default=False, help="wether to enable dynamic sample flag")
    args = parser.parse_args()

    # check if any of sample-qa-root or action json is provided
    if args.config_root == "" and args.action_json == "":
        raise ValueError("Must provide either 'config-root' or 'action-json'.")
    elif args.config_root:
        logging.info("Config root provided. Use config for generation.")
    else:
        logging.info("Use action json file for generation.")

        # process action json into sample qa files format
        created_config_root = prepare_sample_qas(args.action_json)
        args.config_root = created_config_root

    # split exclude action into a list of int
    if args.exclude_action != "":
        args.exclude_actions = [int(action) for action in args.exclude_action.split(const.VIDEO_ACTION_SEP)]
    else:
        args.exclude_actions = []

    create_dir(args.output_root)

    # load question and choices (unified format for both single and two-operator modes)
    question_txt = os.path.join(args.config_root, f"{const.QUESTION}.txt")
    choices_txt = os.path.join(args.config_root, f"{const.CHOICES}.txt")

    args.human_prompts = read_txt(question_txt).replace("\\n", "\n")  # not sure why \n would become \\n
    args.choices = read_txt(choices_txt).split(const.LINE_BREAK)

    # load all available videos
    all_videos = os.listdir(args.video_root)

    # start augmenting
    # Prepare arguments for multiprocessing
    args_list = [
        (
            args.video_root,
            video,
            args.ext,
            args.max_chunk_len,
            args.output_root,
            args.min_frames,
            args.max_frames,
            args.frames_upperbound,
            args.dynamic_sample,
            args,
        )
        for video in all_videos
    ]

    # Use multiprocessing Pool
    # -1 to leave one core for the main process
    with ProcessPoolExecutor(max_workers=cpu_count() - 1) as executor:
        futures = [executor.submit(process_video, args) for args in args_list]
        annotations = [future.result() for future in futures]

    # unpack annotations
    final_annotations = unpack_annotation(annotations)

    # save annotations
    dump_json(os.path.join(args.output_root, f"{args.output_name}.json"), final_annotations)

    # copy all videos to videos folder
    create_dir(os.path.join(args.output_root, "videos"))
    all_prc_videos = glob.glob(os.path.join(args.output_root, "*", f"*.{args.ext}"))

    for i, cur_video in enumerate(all_prc_videos):
        shutil.copyfile(cur_video, os.path.join(args.output_root, "videos", os.path.basename(cur_video)))
