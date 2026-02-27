# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

include(AISAddExecutable)

ais_add_executable(
    NAME hipfile_benchmark
    DEPS hipfile
    SRCS "hipfile-benchmark.cpp"
    SYSINCLS ${HIPFILE_INCLUDE_PATH}
)
