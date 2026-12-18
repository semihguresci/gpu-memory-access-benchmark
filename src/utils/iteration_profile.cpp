#include "utils/iteration_profile.hpp"

#include <string_view>

namespace {

int64_t epoch_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
}

} // namespace

IterationProfile::IterationProfile(int run) : run_(run) {
    if (run_ > 0) {
        start_ns_ = epoch_ns();
        start_ = Clock::now();
        last_ = start_;
    }
}

void IterationProfile::finish_phase(int64_t& elapsed_ns) {
    if (run_ > 0) {
        const auto now = Clock::now();
        elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_).count();
        last_ = now;
    }
}

void IterationProfile::mark_prepare() {
    finish_phase(prepare_ns_);
}

void IterationProfile::mark_reference() {
    finish_phase(reference_ns_);
}

void IterationProfile::mark_upload() {
    finish_phase(upload_ns_);
}

void IterationProfile::mark_dispatch() {
    finish_phase(dispatch_ns_);
}

void IterationProfile::mark_readback() {
    finish_phase(readback_ns_);
}

void IterationProfile::mark_validation() {
    finish_phase(validation_ns_);
    if (run_ > 0) {
        end_ns_ = epoch_ns();
    }
}

void IterationProfile::append_notes(std::string& notes) const {
    if (run_ <= 0) {
        return;
    }
    const auto append = [&](std::string_view key, int64_t value) {
        if (value >= 0) {
            if (!notes.empty()) {
                notes += ';';
            }
            notes += key;
            notes += '=';
            notes += std::to_string(value);
        }
    };
    append("profile_run", run_);
    append("profile_start_ns", start_ns_);
    append("profile_end_ns", end_ns_);
    append("full_wall_ns", std::chrono::duration_cast<std::chrono::nanoseconds>(last_ - start_).count());
    append("prepare_ns", prepare_ns_);
    append("reference_ns", reference_ns_);
    append("upload_wall_ns", upload_ns_);
    append("dispatch_wall_ns", dispatch_ns_);
    append("readback_wall_ns", readback_ns_);
    append("validation_ns", validation_ns_);
}
