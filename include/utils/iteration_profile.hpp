#ifndef GPU_MEMORY_LAYOUT_UTILS_ITERATION_PROFILE_HPP
#define GPU_MEMORY_LAYOUT_UTILS_ITERATION_PROFILE_HPP

#include <chrono>
#include <cstdint>
#include <string>

// Host-side timings for a single verified iteration. Each mark ends a phase.
// The epoch endpoints join the independent telemetry stream; all elapsed times
// use a monotonic clock. Omitted phases have no field in the exported notes.
class IterationProfile {
  public:
    explicit IterationProfile(int run);
    void mark_prepare();
    void mark_reference();
    void mark_upload();
    void mark_dispatch();
    void mark_readback();
    void mark_validation();
    void append_notes(std::string& notes) const;

  private:
    using Clock = std::chrono::steady_clock;
    void finish_phase(int64_t& elapsed_ns);

    int run_;
    Clock::time_point start_;
    Clock::time_point last_;
    int64_t start_ns_ = 0;
    int64_t end_ns_ = 0;
    int64_t prepare_ns_ = -1;
    int64_t reference_ns_ = -1;
    int64_t upload_ns_ = -1;
    int64_t dispatch_ns_ = -1;
    int64_t readback_ns_ = -1;
    int64_t validation_ns_ = -1;
};

#endif // GPU_MEMORY_LAYOUT_UTILS_ITERATION_PROFILE_HPP
