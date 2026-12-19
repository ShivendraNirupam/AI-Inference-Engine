#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <immintrin.h>
#include <thread>
#include <vector>

class ThreadPool {
public:
    using Job = std::function<void(int id, int n)>;

    explicit ThreadPool(int n) : n_(n) {
        for (int id = 1; id < n_; ++id) threads_.emplace_back([this, id] { worker(id); });
    }

    ~ThreadPool() {
        stop_.store(true);
        epoch_.fetch_add(1);
        epoch_.notify_all();
        for (std::thread& t : threads_) t.join();
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Runs job(id, n) on every thread and returns when all have finished
    void run(const Job& job) {
        if (n_ > 1) {
            job_ = &job;
            pending_.store(n_ - 1, std::memory_order_relaxed);
            epoch_.fetch_add(1);                 // the "go" signal
            epoch_.notify_all();                 // wakes any that fell asleep
        }
        job(0, n_);                              // this thread works too
        if (n_ > 1)
            while (pending_.load(std::memory_order_acquire) != 0) _mm_pause();
    }

private:
    void worker(int id) {
        uint64_t seen = 0;
        while (true) {
            int spins = 0;
            while (epoch_.load(std::memory_order_acquire) == seen) {
                if (++spins < 20000) _mm_pause();
                else epoch_.wait(seen);          // idle for a while: sleep
            }
            ++seen;
            if (stop_.load()) return;
            (*job_)(id, n_);
            pending_.fetch_sub(1, std::memory_order_release);
        }
    }

    int n_;
    const Job* job_ = nullptr;
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int> pending_{0};
    std::atomic<bool> stop_{false};
    std::vector<std::thread> threads_;           // last, so it starts after the rest exist
};