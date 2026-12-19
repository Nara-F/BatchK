#pragma once
#include "runtime.hpp"
namespace batchk {
std::unique_ptr<Engine> cuda_engine(const std::vector<Vector>& db, Config config);
}
