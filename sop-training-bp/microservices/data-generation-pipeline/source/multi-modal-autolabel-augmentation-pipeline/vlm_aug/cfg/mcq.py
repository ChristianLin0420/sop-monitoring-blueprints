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


# Unified question template for both single-operator and two-operator modes
# Focus: recognize which actions are present in the video (not temporal order)
QUESTION_TEMPLATE = """<video>\\nThere are [STEP] possible steps for the SOP (Standard Operation Procedure) of the given video.
What steps are being performed in this video?
"""

# Legacy: kept for backward compatibility but not used in unified mode
QUESTION_TEMPLATE_CONCURRENT = QUESTION_TEMPLATE