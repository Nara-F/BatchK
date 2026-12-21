#include "search.grpc.pb.h"
#include <grpcpp/grpcpp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <sstream>
using namespace std::chrono;
using namespace batchk;
struct Stats { std::vector<long> us; int failures=0; };
int main(int argc,char** argv) try {
    if (argc<2 || argc>6) throw std::invalid_argument("usage: client 'v1 v2 ...' [threads [calls_each [port [expected_k]]]]");
    int threads=argc>2 ? std::stoi(argv[2]) : 1;
    int calls=argc>3 ? std::stoi(argv[3]) : 1;
    int port=argc>4 ? std::stoi(argv[4]) : 50051;
    int k=argc>5 ? std::stoi(argv[5]) : 10;
    if (k<10 || k>1024) throw std::invalid_argument("invalid k");
    if (threads<1 || threads>128 || calls<1 || calls>1000000 || port<1 || port>65535)
        throw std::invalid_argument("invalid load or port");
    rpc::Query query;
    std::istringstream input(argv[1]);
    float x;
    while (input>>x) query.add_vector(x);
    if (query.vector_size()==0 || !input.eof()) throw std::invalid_argument("invalid query");
    auto channel=grpc::CreateChannel("127.0.0.1:"+std::to_string(port),grpc::InsecureChannelCredentials());
    if (!channel->WaitForConnected(system_clock::now()+seconds(5))) throw std::runtime_error("connection failed");
    auto stub=rpc::Retrieval::NewStub(channel);
    std::vector<std::future<Stats>> jobs;
    auto start=steady_clock::now();
    for (int i=0;i<threads;++i) jobs.push_back(std::async(std::launch::async,[&,i]{
        Stats stats;
        auto request=query;
        request.set_background(i%4==3);
        for (int j=0;j<calls;++j) {
            auto t=steady_clock::now();
            grpc::ClientContext context;
            context.set_deadline(system_clock::now()+seconds(2));
            rpc::Result result;
            auto status=stub->Search(&context,request,&result);
            auto elapsed=duration_cast<microseconds>(steady_clock::now()-t).count();
            if (!status.ok() || result.hits_size()!=k) {
                if (!stats.failures++) std::cerr<<"RPC "<<status.error_code()<<" "<<status.error_message()<<'\n';
                continue;
            }
            stats.us.push_back(elapsed);
            if (!i && !j)
                for (const auto& h : result.hits()) std::cout<<h.row()<<" "<<h.score()<<'\n';
        }
        return stats;
    }));
    Stats total;
    for (auto& job : jobs) {
        auto s=job.get();
        total.us.insert(total.us.end(),s.us.begin(),s.us.end());
        total.failures+=s.failures;
    }
    double seconds_taken=duration<double>(steady_clock::now()-start).count();
    std::sort(total.us.begin(),total.us.end());
    auto n=total.us.size();
    std::cout<<"completed="<<n<<" failed="<<total.failures<<" qps="<<n/seconds_taken;
    if (n) std::cout<<" p50_us="<<total.us[(n-1)/2];
    if (n>=10000) std::cout<<" p99_us="<<total.us[(99*n-1)/100];
    std::cout<<'\n';
    return total.failures ? 1 : 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
