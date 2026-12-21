#pragma once
#include "topk.hpp"
#include <chrono>
#include <condition_variable>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

namespace batchk {
using Clock = std::chrono::steady_clock;
using Hits = std::vector<Hit>;
using Batch = std::vector<const Vector*>;
struct Engine {
    virtual ~Engine() = default;
    virtual std::size_t dimension() const = 0;
    virtual std::vector<Hits> run(std::size_t lane, const Batch& queries) = 0;
};
enum class Status { ok, invalid, full, timeout, closed, failed };
struct Reply { Status status; Hits hits; };
struct Config {
    std::size_t lanes = 2, batch = 32, capacity = 1024;
    std::chrono::microseconds hold{50};
    int k = 10;
};

// The caller owns the engine until shutdown. Each lane has one exclusive worker.
class Runtime {
    struct Job {
        Vector query;
        std::promise<Reply> promise;
    };
    using Queue = std::multimap<Clock::time_point, Job>;
    Engine& engine;
    const Config cfg;
    Queue online, offline;
    std::mutex mutex;
    std::condition_variable changed;
    bool stopping = false;
    std::once_flag stopped;
    std::vector<std::thread> workers;

    void worker(std::size_t lane) {
        std::vector<Queue::node_type> work;
        Batch queries;
        work.reserve(cfg.batch);
        queries.reserve(cfg.batch);
        for (;;) {
            work.clear();
            queries.clear();
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock,[&]{ return stopping || !online.empty() || !offline.empty(); });
                if (online.empty() && offline.empty()) return;
                const auto until = Clock::now()+cfg.hold;
                while (!stopping && !online.empty() && offline.empty() && online.size()<cfg.batch) {
                    if (online.begin()->first<=until) break;
                    auto wake = until;
                    if (Clock::now()>=wake) break;
                    changed.wait_until(lock,wake);
                }
                for (Queue* q : {&online,&offline}) {
                    while (!q->empty() && work.size()<cfg.batch) {
                        auto item = q->extract(q->begin());
                        if (item.key()<=Clock::now()) {
                            item.mapped().promise.set_value({Status::timeout,{}});
                            continue;
                        }
                        queries.push_back(&item.mapped().query);
                        work.push_back(std::move(item));
                    }
                }
            }
            if (work.empty()) continue;
            std::vector<Hits> hits;
            try { hits = engine.run(lane, queries); }
            catch (...) { hits.clear(); }
            for (std::size_t i=0; i<work.size(); ++i) {
                auto& item = work[i];
                auto& promise = item.mapped().promise;
                if (hits.size()!=work.size()) promise.set_value({Status::failed,{}});
                else if (Clock::now()>=item.key()) promise.set_value({Status::timeout,{}});
                else promise.set_value({Status::ok,std::move(hits[i])});
            }
        }
    }
public:
    Runtime(Engine& e, Config c = {}) : engine(e), cfg(c) {
        if (!c.lanes || !c.batch || !c.capacity || c.hold.count()<0)
            throw std::invalid_argument("invalid runtime configuration");
        try {
            for (std::size_t i=0;i<c.lanes;++i) workers.emplace_back(&Runtime::worker,this,i);
        } catch (...) { shutdown(); throw; }
    }
    std::future<Reply> submit(Vector query, Clock::time_point deadline, bool background=false) {
        Job job{std::move(query),{}};
        auto future = job.promise.get_future();
        const bool valid = job.query.size()==engine.dimension() &&
            std::all_of(job.query.begin(),job.query.end(),[](float v){return std::isfinite(v);});
        std::unique_lock<std::mutex> lock(mutex);
        if (stopping) job.promise.set_value({Status::closed,{}});
        else if (!valid) job.promise.set_value({Status::invalid,{}});
        else if (deadline<=Clock::now()) job.promise.set_value({Status::timeout,{}});
        else if (online.size()+offline.size()>=cfg.capacity)
            job.promise.set_value({Status::full,{}});
        else {
            (background ? offline : online).emplace(deadline,std::move(job));
            lock.unlock();
            changed.notify_one();
        }
        return future;
    }
    void shutdown() {
        std::call_once(stopped,[this]{
            {
                std::lock_guard<std::mutex> lock(mutex);
                stopping=true;
            }
            changed.notify_all();
            for (auto& thread : workers) thread.join();
        });
    }
    ~Runtime() { shutdown(); }
};
}
