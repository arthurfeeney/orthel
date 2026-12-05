#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "../config.hpp"

#ifdef ORTHEL_WINDOWS
#include <process.h>
#else
#include <unistd.h>
#endif

namespace orthel {
namespace detail {

inline std::int64_t process_id() {
#ifdef ORTHEL_WINDOWS
  return static_cast<std::int64_t>(_getpid());
#else
  return static_cast<std::int64_t>(getpid());
#endif
}

// Whether the current thread is running a parallel_for chunk
inline bool& in_worker() {
  thread_local bool flag = false;
  return flag;
}

// Marks the current thread as running a chunk for its lifetime, so nested
// calls to parallel_for are serial.
struct Nested {
  bool previous = in_worker();
  Nested() { in_worker() = true; }
  ~Nested() { in_worker() = previous; }
  Nested(const Nested&) = delete;
  Nested& operator=(const Nested&) = delete;
  Nested(Nested&&) = delete;
  Nested& operator=(Nested&&) = delete;
};

}  // namespace detail

// A basic thread pool using std::thread.
//
// ThreadPool::global().parallel_for(n, nthreads, fn) calls fn(first, last)
// on contiguous chunks covering [0, n), using the calling thread and up to
// nthreads - 1 persistent workers. It is blocking: the caller does not
// return until every chunk is done.
//
// * The caller works on chunks too, so a call always finishes, even when
//   every worker is busy with another caller's job. Several threads can
//   call parallel_for at once.
// * Nested calls to parallel_for are run serially, so nested calls neither
//   deadlock nor oversubscribe the cores.
// * The first exception a chunk throws is rethrown in the caller once the
//   other chunks have finished.
// * shutdown() joins the workers; parallel_for runs serially from then on.
//   It is safe while other threads are inside parallel_for (each caller
//   finishes its own job) and may be called more than once. The destructor
//   joins the workers the same way, so the global pool is shut down and freed
//   at exit.
// * After fork(), parallel_for in the child runs serially on the calling
//   thread. Threads do not survive a fork, and the pool's state (its locks
//   included) may have been mid-update, so the child never touches it: not
//   to run work, and not to destroy it. Only the process that created the
//   pool cleans it up. A child's copy is reclaimed by the OS at exit.
class ThreadPool {
 public:
  ThreadPool() : state_(new State) {}
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  ThreadPool(ThreadPool&&) = delete;
  ThreadPool& operator=(ThreadPool&&) = delete;

  ~ThreadPool() {
    // A forked child's copy, or exit() called from inside a chunk (a thread
    // cannot join itself): leave the state alone, as explained above.
    if (detail::process_id() != owner_ || detail::in_worker()) return;
    stop_and_join();
    delete state_;
  }

  // The process-wide pool, shut down when the program exits. The plan
  // caches used by the kernels are created first, so they outlive it.
  static ThreadPool& global() {
    static ThreadPool pool;
    return pool;
  }

  // Join the workers. Afterwards parallel_for runs serially. Callers already
  // inside parallel_for finish their jobs (on their own thread if need be).
  void shutdown() {
    if (detail::in_worker())
      throw std::logic_error("ThreadPool::shutdown called inside parallel_for");
    stop_and_join();
  }

  // The number of worker threads running.
  std::int64_t size() const {
    std::scoped_lock lock(state_->mutex);
    return static_cast<std::int64_t>(state_->workers.size());
  }

  // Call fn(first, last) on chunks covering [0, count), on up to nthreads
  // threads including this one.
  // Blocking: the caller is blocked until every chunk has finished. It runs
  // chunks itself while any are left, then sleeps until the workers finish
  // theirs.
  template <class F>
  void parallel_for(std::int64_t count, std::int64_t nthreads, F&& fn) {
    if (count <= 0) return;
    nthreads = std::min(nthreads, count);
    // Serial when one thread is enough, inside a chunk (nested), or in a
    // forked child, whose copy of the pool has no threads.
    if (nthreads <= 1 || detail::in_worker() || detail::process_id() != owner_) {
      detail::Nested guard;
      fn(std::int64_t{0}, count);
      return;
    }
    // A few chunks per thread balances uneven cores (performance and
    // efficiency cores) and uneven chunks.
    auto job = std::make_shared<Job>();
    job->count = count;
    job->chunks = std::min(count, 4 * nthreads);
    job->fn = [&fn](std::int64_t first, std::int64_t last) { fn(first, last); };

    {
      std::scoped_lock lock(state_->mutex);
      if (!state_->stop) {  // after shutdown() the caller does every chunk
        while (static_cast<std::int64_t>(state_->workers.size()) < nthreads - 1)
          state_->workers.emplace_back([state = state_] { run(*state); });
        for (std::int64_t i = 0; i < nthreads - 1; ++i)
          state_->tasks.emplace_back([job] { job->work(); });
      }
    }
    state_->wake.notify_all();

    {
      detail::Nested guard;
      job->work();
    }
    std::unique_lock<std::mutex> lock(job->mutex);
    job->finished.wait(lock, [&] { return job->done == job->chunks; });
    if (job->error) std::rethrow_exception(job->error);
  }

 private:
  // Stop and join the workers. Unlike shutdown() it has no check to throw, so
  // the destructor can call it; the destructor never runs it inside a chunk.
  void stop_and_join() {
    std::vector<std::thread> workers;
    {
      std::scoped_lock lock(state_->mutex);
      state_->stop = true;
      workers.swap(state_->workers);
    }
    state_->wake.notify_all();
    for (auto& worker : workers) worker.join();
  }

  // Everything the workers share. Allocated separately so that a process
  // that must not touch it (see ~ThreadPool) can leave it alone.
  struct State {
    std::mutex mutex;
    std::condition_variable wake;
    std::deque<std::function<void()>> tasks;
    std::vector<std::thread> workers;
    bool stop = false;
  };

  // One parallel_for. Workers may pick up its tasks after every chunk is
  // done; they then find nothing to claim, so `fn` (which refers to the
  // caller's stack) is only called while the caller is still waiting.
  struct Job {
    std::int64_t count = 0, chunks = 0;
    std::function<void(std::int64_t, std::int64_t)> fn;
    std::atomic<std::int64_t> next{0};
    std::mutex mutex;
    std::condition_variable finished;
    std::int64_t done = 0;
    std::exception_ptr error;

    void work() {
      for (std::int64_t chunk; (chunk = next.fetch_add(1)) < chunks;) {
        std::exception_ptr caught;
        try {
          fn(chunk * count / chunks, (chunk + 1) * count / chunks);
        } catch (...) {
          caught = std::current_exception();
        }
        std::scoped_lock lock(mutex);
        if (caught && !error) error = caught;
        if (++done == chunks) finished.notify_all();
      }
    }
  };

  static void run(State& state) {
    detail::in_worker() = true;
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(state.mutex);
        state.wake.wait(lock, [&] { return state.stop || !state.tasks.empty(); });
        if (state.stop && state.tasks.empty()) return;  // finish queued tasks
        task = std::move(state.tasks.front());
        state.tasks.pop_front();
      }
      task();
    }
  }

  // The id of the process that made and owns the thread pool.
  const std::int64_t owner_ = detail::process_id();
  State* state_;  // deleted only by the owning process, after the join
};

}  // namespace orthel
