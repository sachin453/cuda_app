#pragma once

#include <chrono>
#include <string>
#include <iostream>
#include <mutex>

class Timer {
public:
    explicit Timer(std::string name = "Timer")
        : name_(std::move(name)),
          start_(std::chrono::high_resolution_clock::now())
    {}

    ~Timer() {
        auto end = std::chrono::high_resolution_clock::now();
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(end - start_).count();

        // Thread-safe print: multiple timers can destruct concurrently without garbled output
        std::lock_guard<std::mutex> lock(print_mutex_);
        std::cout << "[" << name_ << "] " << (us / 1000.0) << " ms\n";
    }

    // Disable copy (you don't want two timers measuring from the same start)
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;

    // Allow move (optional)
    Timer(Timer&&) = default;
    Timer& operator=(Timer&&) = default;

private:
    std::string name_;
    std::chrono::high_resolution_clock::time_point start_;
    static inline std::mutex print_mutex_;  // C++17 inline static
};
