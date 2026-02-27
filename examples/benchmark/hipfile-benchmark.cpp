/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hipfile.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr size_t kMaxSweepBatch = 32768;
constexpr size_t kDefaultSweepStart = 8;
constexpr size_t kDefaultSweepMax = 1U << 20;
constexpr int    kWarmupIters = 5;

enum class OpType
{
    Read,
    Write,
};

struct Config
{
    OpType      op_type             = OpType::Read;
    size_t      buffer_size         = 32768;
    size_t      transfer_batch_size = 256;
    bool        sweep               = false;
    bool        sweep_batch         = false;
    size_t      sweep_start_size    = kDefaultSweepStart;
    size_t      sweep_max_size      = kDefaultSweepMax;
    int         iters               = 128;
    std::string src_file;
    std::string dst_file;
};

struct Stats
{
    double total_mem_mb     = 0.0;
    double avg_duration_us  = 0.0;
    double min_duration_us  = 0.0;
    double avg_bw_gbps      = 0.0;
    double max_bw_gbps      = 0.0;
};

static inline bool
is_power_of_two(size_t value)
{
    return (value > 0) && ((value & (value - 1)) == 0);
}

static inline size_t
align_up(size_t value, size_t align)
{
    return (value + align - 1) & ~(align - 1);
}

static bool
mul_overflow(size_t a, size_t b)
{
    if (a == 0 || b == 0) {
        return false;
    }
    return a > (std::numeric_limits<size_t>::max() / b);
}

static void
print_usage(const char *prog)
{
    std::cerr << "Usage:\n"
              << "  " << prog << " --op-type <read|write> [options]\n\n"
              << "Required args by mode:\n"
              << "  read : --src-file <path>\n"
              << "  write: --dst-file <path>\n\n"
              << "Options:\n"
              << "  --buffer-size <bytes>          Default: 32768\n"
              << "  --transfer-batch-size <count>  Default: 256\n"
              << "  --all                          Sweep msg size from --sweep-start-size to --sweep-max-size\n"
              << "  --sweep-start-size <bytes>     Default: 8\n"
              << "  --sweep-max-size <bytes>       Default: 2^20\n"
              << "  --all-batch                    Sweep batch size from 1 to 32768\n"
              << "  --iters <n>                    Default: 128\n";
}

static bool
parse_positive_int(const char *text, size_t *value)
{
    if (!text || !value) {
        return false;
    }
    char *end = nullptr;
    errno     = 0;
    auto v    = strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || v == 0) {
        return false;
    }
    *value = static_cast<size_t>(v);
    return true;
}

static int
parse_args(int argc, char **argv, Config *cfg)
{
    if (!cfg) {
        return 1;
    }

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        auto need_value = [&](const std::string &name) -> const char * {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--op-type") {
            const char *value = need_value(arg);
            if (!value) {
                return 1;
            }
            if (strcmp(value, "read") == 0) {
                cfg->op_type = OpType::Read;
            } else if (strcmp(value, "write") == 0) {
                cfg->op_type = OpType::Write;
            } else {
                std::cerr << "Invalid --op-type: " << value << "\n";
                return 1;
            }
        } else if (arg == "--buffer-size") {
            const char *value = need_value(arg);
            if (!value || !parse_positive_int(value, &cfg->buffer_size)) {
                std::cerr << "Invalid --buffer-size\n";
                return 1;
            }
        } else if (arg == "--transfer-batch-size") {
            const char *value = need_value(arg);
            if (!value || !parse_positive_int(value, &cfg->transfer_batch_size)) {
                std::cerr << "Invalid --transfer-batch-size\n";
                return 1;
            }
        } else if (arg == "--all") {
            cfg->sweep = true;
        } else if (arg == "--sweep-start-size") {
            const char *value = need_value(arg);
            if (!value || !parse_positive_int(value, &cfg->sweep_start_size)) {
                std::cerr << "Invalid --sweep-start-size\n";
                return 1;
            }
        } else if (arg == "--sweep-max-size") {
            const char *value = need_value(arg);
            if (!value || !parse_positive_int(value, &cfg->sweep_max_size)) {
                std::cerr << "Invalid --sweep-max-size\n";
                return 1;
            }
        } else if (arg == "--all-batch") {
            cfg->sweep_batch = true;
        } else if (arg == "--iters") {
            size_t parsed = 0;
            const char *value = need_value(arg);
            if (!value || !parse_positive_int(value, &parsed)) {
                std::cerr << "Invalid --iters\n";
                return 1;
            }
            if (parsed > static_cast<size_t>(std::numeric_limits<int>::max())) {
                std::cerr << "--iters is too large\n";
                return 1;
            }
            cfg->iters = static_cast<int>(parsed);
        } else if (arg == "--src-file") {
            const char *value = need_value(arg);
            if (!value) {
                return 1;
            }
            cfg->src_file = value;
        } else if (arg == "--dst-file") {
            const char *value = need_value(arg);
            if (!value) {
                return 1;
            }
            cfg->dst_file = value;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 2;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    if (cfg->sweep_start_size > cfg->sweep_max_size) {
        std::cerr << "--sweep-start-size must be <= --sweep-max-size\n";
        return 1;
    }
    if (cfg->transfer_batch_size == 0 || cfg->buffer_size == 0 || cfg->iters <= 0) {
        std::cerr << "buffer-size, transfer-batch-size, and iters must be positive\n";
        return 1;
    }
    if (cfg->op_type == OpType::Read && cfg->src_file.empty()) {
        std::cerr << "--src-file is required for read benchmark\n";
        return 1;
    }
    if (cfg->op_type == OpType::Write && cfg->dst_file.empty()) {
        std::cerr << "--dst-file is required for write benchmark\n";
        return 1;
    }
    return 0;
}

class HipFileIoBenchmark
{
public:
    explicit HipFileIoBenchmark(Config cfg)
        : cfg_(std::move(cfg))
    {
    }

    ~HipFileIoBenchmark()
    {
        cleanup();
    }

    int initialize()
    {
        int rc = setup_file();
        if (rc != 0) {
            return rc;
        }

        const size_t max_msg = cfg_.sweep ? std::max(cfg_.buffer_size, cfg_.sweep_max_size) : cfg_.buffer_size;
        const size_t max_batch = cfg_.sweep_batch ? kMaxSweepBatch : cfg_.transfer_batch_size;
        const size_t aligned_max_msg = align_up(max_msg, block_size_);

        if (mul_overflow(aligned_max_msg, max_batch)) {
            std::cerr << "Max benchmark footprint overflows size_t\n";
            return 1;
        }
        devbuf_size_ = aligned_max_msg * max_batch;
        if (devbuf_size_ == 0) {
            std::cerr << "Computed device buffer size is zero\n";
            return 1;
        }

        if (cfg_.op_type == OpType::Read) {
            if (file_size_ < devbuf_size_) {
                std::cerr << "Source file is too small for max benchmark shape: need at least "
                          << devbuf_size_ << " bytes, got " << file_size_ << "\n";
                return 1;
            }
        } else {
            if (ftruncate(fd_, static_cast<off_t>(devbuf_size_)) != 0) {
                std::cerr << "Failed to pre-size destination file: " << strerror(errno) << "\n";
                return 1;
            }
        }

        hipError_t hip_err = hipMalloc(&devbuf_, devbuf_size_);
        if (hip_err != hipSuccess) {
            std::cerr << "hipMalloc failed: " << hip_err << "\n";
            return 1;
        }
        hip_err = hipMemset(devbuf_, 0x5A, devbuf_size_);
        if (hip_err != hipSuccess) {
            std::cerr << "hipMemset failed: " << hip_err << "\n";
            return 1;
        }

        hipFileError_t err = hipFileDriverOpen();
        if (err.err != hipFileSuccess) {
            std::cerr << "hipFileDriverOpen failed: " << err.err << "\n";
            return 1;
        }
        driver_opened_ = true;

        err = hipFileHandleRegister(&file_handle_, &file_descr_);
        if (err.err != hipFileSuccess) {
            std::cerr << "hipFileHandleRegister failed: " << err.err << "\n";
            return 1;
        }
        file_handle_registered_ = true;

        err = hipFileBufRegister(devbuf_, devbuf_size_, 0);
        if (err.err != hipFileSuccess) {
            std::cerr << "hipFileBufRegister failed: " << err.err << "\n";
            return 1;
        }
        devbuf_registered_ = true;
        return 0;
    }

    void print_config() const
    {
        std::cout << "hipFile Benchmark Configurations:\n";
        std::cout << "  op_type: " << (cfg_.op_type == OpType::Read ? "read" : "write") << "\n";
        if (cfg_.op_type == OpType::Read) {
            std::cout << "  src_file: " << cfg_.src_file << "\n";
        } else {
            std::cout << "  dst_file: " << cfg_.dst_file << "\n";
        }
        std::cout << "  block_size: " << block_size_ << " B\n";
        std::cout << "  buffer_size: " << cfg_.buffer_size << " B\n";
        std::cout << "  transfer_batch_size: " << cfg_.transfer_batch_size << "\n";
        std::cout << "  all: " << (cfg_.sweep ? "true" : "false") << "\n";
        if (cfg_.sweep) {
            std::cout << "  sweep_start_size: " << cfg_.sweep_start_size << "\n";
            std::cout << "  sweep_max_size: " << cfg_.sweep_max_size << "\n";
        }
        std::cout << "  all_batch: " << (cfg_.sweep_batch ? "true" : "false") << "\n";
        std::cout << "  iters: " << cfg_.iters << "\n\n";
    }

    int run()
    {
        // Warmup to match benchmark.py flow.
        for (int i = 0; i < kWarmupIters; ++i) {
            if (run_once(cfg_.buffer_size, cfg_.transfer_batch_size) < 0) {
                return 1;
            }
        }

        std::vector<std::vector<std::string>> rows;
        if (cfg_.sweep) {
            size_t cur = cfg_.sweep_start_size;
            while (cur <= cfg_.sweep_max_size) {
                Stats s;
                if (run_and_compute(cur, cfg_.transfer_batch_size, &s) != 0) {
                    return 1;
                }
                rows.push_back(format_row(cur, cfg_.transfer_batch_size, s));
                if (cur > (std::numeric_limits<size_t>::max() / 2)) {
                    break;
                }
                cur *= 2;
            }
        } else if (cfg_.sweep_batch) {
            size_t cur_batch = 1;
            while (cur_batch <= kMaxSweepBatch) {
                Stats s;
                if (run_and_compute(cfg_.buffer_size, cur_batch, &s) != 0) {
                    return 1;
                }
                rows.push_back(format_row(cfg_.buffer_size, cur_batch, s));
                if (cur_batch > (std::numeric_limits<size_t>::max() / 2)) {
                    break;
                }
                cur_batch *= 2;
            }
        } else {
            Stats s;
            if (run_and_compute(cfg_.buffer_size, cfg_.transfer_batch_size, &s) != 0) {
                return 1;
            }
            rows.push_back(format_row(cfg_.buffer_size, cfg_.transfer_batch_size, s));
        }

        print_table(rows);
        return 0;
    }

private:
    int setup_file()
    {
        struct stat st;
        const std::string &path = cfg_.op_type == OpType::Read ? cfg_.src_file : cfg_.dst_file;

        int flags = (cfg_.op_type == OpType::Read) ? O_RDONLY : (O_WRONLY | O_CREAT | O_TRUNC);
        fd_ = open(path.c_str(), flags | O_DIRECT, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH);
        if (fd_ < 0) {
            std::cerr << "Failed to open " << path << ": " << strerror(errno) << "\n";
            return 1;
        }

        if (fstat(fd_, &st) != 0) {
            std::cerr << "Failed to stat " << path << ": " << strerror(errno) << "\n";
            return 1;
        }

        block_size_ = static_cast<size_t>(st.st_blksize);
        if (!is_power_of_two(block_size_)) {
            std::cerr << "Unexpected block size (not power of 2): " << block_size_ << "\n";
            return 1;
        }
        file_size_ = static_cast<size_t>(st.st_size);

        file_descr_.type      = hipFileHandleTypeOpaqueFD;
        file_descr_.handle.fd = fd_;
        return 0;
    }

    void cleanup()
    {
        if (devbuf_registered_) {
            hipFileBufDeregister(devbuf_);
            devbuf_registered_ = false;
        }
        if (file_handle_registered_) {
            hipFileHandleDeregister(file_handle_);
            file_handle_registered_ = false;
        }
        if (driver_opened_) {
            hipFileDriverClose();
            driver_opened_ = false;
        }
        if (devbuf_) {
            hipFree(devbuf_);
            devbuf_ = nullptr;
        }
        if (fd_ >= 0) {
            close(fd_);
            fd_ = -1;
        }
    }

    double run_once(size_t msg_size, size_t transfer_batch_size)
    {
        const size_t aligned_msg_size = align_up(msg_size, block_size_);
        if (mul_overflow(aligned_msg_size, transfer_batch_size)) {
            std::cerr << "Request footprint overflows size_t\n";
            return -1.0;
        }
        const size_t required = aligned_msg_size * transfer_batch_size;
        if (required > devbuf_size_) {
            std::cerr << "Request exceeds allocated GPU buffer\n";
            return -1.0;
        }
        if (cfg_.op_type == OpType::Read && required > file_size_) {
            std::cerr << "Read request exceeds source file size\n";
            return -1.0;
        }

        const auto st = std::chrono::steady_clock::now();
        for (size_t i = 0; i < transfer_batch_size; ++i) {
            const auto file_offset = static_cast<off_t>(i * aligned_msg_size);
            const auto dev_offset  = static_cast<off_t>(i * aligned_msg_size);
            ssize_t ret            = 0;
            if (cfg_.op_type == OpType::Read) {
                ret = hipFileRead(file_handle_, devbuf_, aligned_msg_size, file_offset, dev_offset);
            } else {
                ret = hipFileWrite(file_handle_, devbuf_, aligned_msg_size, file_offset, dev_offset);
            }
            if (ret < 0) {
                std::cerr << "hipFile " << (cfg_.op_type == OpType::Read ? "read" : "write")
                          << " failed at op " << i << ": " << ret << " ("
                          << (IS_HIPFILE_ERR(ret) ? HIPFILE_ERRSTR(ret) : strerror(errno)) << ")\n";
                return -1.0;
            }
            if (static_cast<size_t>(ret) != aligned_msg_size) {
                std::cerr << "Short IO at op " << i << ": expected " << aligned_msg_size
                          << ", got " << ret << "\n";
                return -1.0;
            }
        }
        const auto ed = std::chrono::steady_clock::now();
        std::chrono::duration<double> sec = ed - st;
        return sec.count();
    }

    int run_and_compute(size_t msg_size, size_t transfer_batch_size, Stats *stats)
    {
        if (!stats) {
            return 1;
        }
        std::vector<double> latency;
        latency.reserve(static_cast<size_t>(cfg_.iters));
        for (int i = 0; i < cfg_.iters; ++i) {
            const double duration = run_once(msg_size, transfer_batch_size);
            if (duration <= 0.0) {
                return 1;
            }
            latency.push_back(duration);
        }

        const double total_mem_mb = static_cast<double>(msg_size) * static_cast<double>(transfer_batch_size) / 1.0e6;
        const double avg_duration = std::accumulate(latency.begin(), latency.end(), 0.0) / latency.size();
        const double min_duration = *std::min_element(latency.begin(), latency.end());
        stats->total_mem_mb       = total_mem_mb;
        stats->avg_duration_us    = avg_duration * 1.0e6;
        stats->min_duration_us    = min_duration * 1.0e6;
        stats->avg_bw_gbps        = (total_mem_mb / 1.0e3) / avg_duration;
        stats->max_bw_gbps        = (total_mem_mb / 1.0e3) / min_duration;
        return 0;
    }

    static std::string format_double(double value)
    {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.2f", value);
        return buf;
    }

    static std::vector<std::string> format_row(size_t msg_size, size_t transfer_batch_size, const Stats &s)
    {
        return {
            std::to_string(msg_size),
            std::to_string(transfer_batch_size),
            format_double(s.total_mem_mb),
            format_double(s.max_bw_gbps),
            format_double(s.avg_bw_gbps),
            format_double(s.min_duration_us),
            format_double(s.avg_duration_us),
        };
    }

    void print_table(const std::vector<std::vector<std::string>> &rows) const
    {
        const std::vector<std::string> headers = {
            "MsgSize (B)",
            "BatchSize",
            "TotalSize (MB)",
            "Max BW (GB/s)",
            "Avg BW (GB/s)",
            "Min Lat (us)",
            "Avg Lat (us)",
        };
        std::vector<size_t> widths(headers.size(), 0);
        for (size_t i = 0; i < headers.size(); ++i) {
            widths[i] = headers[i].size();
        }
        for (const auto &row : rows) {
            for (size_t i = 0; i < row.size(); ++i) {
                widths[i] = std::max(widths[i], row[i].size());
            }
        }

        const std::string title = std::string("hipFile Benchmark: ") + (cfg_.op_type == OpType::Read ? "READ" : "WRITE");
        std::cout << title << "\n";

        auto print_separator = [&]() {
            std::cout << '+';
            for (size_t w : widths) {
                std::cout << std::string(w + 2, '-') << '+';
            }
            std::cout << "\n";
        };

        print_separator();
        std::cout << '|';
        for (size_t i = 0; i < headers.size(); ++i) {
            std::cout << ' ' << std::left << std::setw(static_cast<int>(widths[i])) << headers[i] << " |";
        }
        std::cout << "\n";
        print_separator();
        for (const auto &row : rows) {
            std::cout << '|';
            for (size_t i = 0; i < row.size(); ++i) {
                std::cout << ' ' << std::left << std::setw(static_cast<int>(widths[i])) << row[i] << " |";
            }
            std::cout << "\n";
        }
        print_separator();
    }

private:
    Config          cfg_;
    int             fd_                     = -1;
    size_t          file_size_              = 0;
    size_t          block_size_             = 0;
    size_t          devbuf_size_            = 0;
    void           *devbuf_                 = nullptr;
    hipFileDescr_t  file_descr_             = {};
    hipFileHandle_t file_handle_            = nullptr;
    bool            driver_opened_          = false;
    bool            file_handle_registered_ = false;
    bool            devbuf_registered_      = false;
};

} // namespace

int
main(int argc, char **argv)
{
    Config cfg;
    const int parse_rc = parse_args(argc, argv, &cfg);
    if (parse_rc == 2) {
        return 0;
    }
    if (parse_rc != 0) {
        print_usage(argv[0]);
        return 1;
    }

    HipFileIoBenchmark benchmark(cfg);
    if (benchmark.initialize() != 0) {
        return 1;
    }
    benchmark.print_config();
    return benchmark.run();
}
