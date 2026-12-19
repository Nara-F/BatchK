#include "runtime.hpp"
#include <cassert>
#include <iostream>
using namespace batchk;
using namespace std::chrono_literals;
struct Gate : Engine {
    std::promise<void> started, release;
    std::vector<int> order;
    std::size_t dimension() const override { return 1; }
    std::vector<Hits> run(std::size_t, const Batch& batch) override {
        if (order.empty()) {
            started.set_value();
            release.get_future().wait();
        }
        std::vector<Hits> out;
        for (auto q : batch) {
            int v = q->front();
            order.push_back(v);
            if (v==-1) throw std::runtime_error("backend failure");
            out.push_back({{double(v),0}});
        }
        return out;
    }
};
int main() {
    Gate gate;
    Runtime service(gate,{1,2,3,0us});
    auto t=Clock::now();
    assert(service.submit({NAN},t+1s).get().status==Status::invalid);
    assert(service.submit({},t+1s).get().status==Status::invalid);
    assert(service.submit({1},t).get().status==Status::timeout);
    auto first=service.submit({0},t+5s);
    if (gate.started.get_future().wait_for(1s)!=std::future_status::ready) return 1;
    auto bg=service.submit({3},t+1s,true);
    auto later=service.submit({2},t+4s);
    auto early=service.submit({1},t+3s);
    assert(service.submit({4},t+1s).get().status==Status::full);
    gate.release.set_value();
    assert(bg.get().hits.front().score==3);
    assert(first.get().status==Status::ok && later.get().status==Status::ok);
    assert(early.get().hits.front().score==1);
    assert((gate.order==std::vector<int>{0,1,2,3}));
    assert(service.submit({-1},t+5s).get().status==Status::failed);
    auto last=service.submit({4},t+5s);
    service.shutdown();
    assert(last.get().status==Status::ok);
    assert(service.submit({0},t+5s).get().status==Status::closed);
    Gate slow;
    Runtime pending(slow,{1,1,2,0us});
    auto expiry=Clock::now()+20ms;
    auto running=pending.submit({5},expiry);
    if (slow.started.get_future().wait_for(1s)!=std::future_status::ready) return 1;
    auto queued=pending.submit({6},expiry);
    std::this_thread::sleep_until(expiry);
    slow.release.set_value();
    assert(running.get().status==Status::timeout);
    assert(queued.get().status==Status::timeout);
    assert((slow.order==std::vector<int>{5}));
    std::cout<<"PASS: bounded runtime, EDF, errors and drain\n";
}
