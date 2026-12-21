#include "cuda_engine.hpp"
#include "search.grpc.pb.h"
#include <grpcpp/grpcpp.h>
#include <fstream>
#include <iostream>
#include <csignal>
#include <pthread.h>

using namespace batchk;
using namespace std::chrono;
class Service final : public rpc::Retrieval::Service {
    Runtime& runtime;
public:
    explicit Service(Runtime& r) : runtime(r) {}
    grpc::Status Search(grpc::ServerContext* ctx, const rpc::Query* request,
                        rpc::Result* result) override {
        using Code=grpc::StatusCode;
        auto now=system_clock::now();
        if (ctx->deadline()<=now) return {Code::DEADLINE_EXCEEDED,"expired"};
        auto until=std::min(ctx->deadline(),now+seconds(30));
        auto deadline=Clock::now()+duration_cast<Clock::duration>(until-now);
        auto future=runtime.submit(Vector(request->vector().begin(),request->vector().end()),
                                   deadline, request->background());
        if (future.wait_until(deadline)!=std::future_status::ready)
            return {Code::DEADLINE_EXCEEDED,"expired"};
        auto reply=future.get();
        switch (reply.status) {
        case Status::invalid: return {Code::INVALID_ARGUMENT,"dimension mismatch or nonfinite input"};
        case Status::full: return {Code::RESOURCE_EXHAUSTED,"queue full"};
        case Status::timeout: return {Code::DEADLINE_EXCEEDED,"expired"};
        case Status::closed: return {Code::UNAVAILABLE,"draining"};
        case Status::failed: return {Code::INTERNAL,"search failed"};
        case Status::ok: break;
        }
        for (auto h : reply.hits) {
            auto item=result->add_hits();
            item->set_row(h.id);
            item->set_score(h.score);
        }
        return grpc::Status::OK;
    }
};

int main(int argc,char** argv) try {
    if (argc<2 || argc>6) throw std::invalid_argument("usage: server DB [lanes [batch [port [k]]]]");
    Config config;
    config.capacity=64;
    if (argc>2) config.lanes=std::stoul(argv[2]);
    if (argc>3) config.batch=std::stoul(argv[3]);
    int port=argc>4 ? std::stoi(argv[4]) : 50051;
    if (argc>5) config.k=std::stoi(argv[5]);
    if (port<1 || port>65535) throw std::invalid_argument("invalid port");
    std::ifstream file(argv[1]);
    int n,d;
    if (!(file>>n>>d) || n<10 || n>max_cuda_rows || d<1 || d>2048)
        throw std::invalid_argument("expected N D then N rows");
    std::vector<Vector> db;
    for (int i=0;i<n;++i) {
        Vector row(d);
        for (auto& value : row)
            if (!(file>>value)) throw std::invalid_argument("invalid row "+std::to_string(i));
        db.push_back(std::move(row));
    }
    std::string extra;
    if (file>>extra) throw std::invalid_argument("trailing database values");
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals,SIGTERM);
    sigaddset(&signals,SIGINT);
    if (pthread_sigmask(SIG_BLOCK,&signals,nullptr)) throw std::runtime_error("signal mask failed");
    auto engine=cuda_engine(db,config);
    db.clear();
    Runtime runtime(*engine,config);
    Service service(runtime);
    grpc::ServerBuilder builder;
    grpc::ResourceQuota quota;
    quota.SetMaxThreads(96);
    builder.SetResourceQuota(quota);
    builder.SetMaxReceiveMessageSize(16384);
    builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT,0);
    auto addr="127.0.0.1:"+std::to_string(port);
    builder.AddListeningPort(addr,grpc::InsecureServerCredentials());
    builder.RegisterService(&service);
    auto server=builder.BuildAndStart();
    if (!server) throw std::runtime_error("cannot start service");
    std::cout<<"READY "<<addr<<" rows="<<n<<" dim="<<d<<" k="<<config.k<<std::endl;
    int signal;
    sigwait(&signals,&signal);
    server->Shutdown(system_clock::now()+seconds(5));
    server->Wait();
    runtime.shutdown();
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
