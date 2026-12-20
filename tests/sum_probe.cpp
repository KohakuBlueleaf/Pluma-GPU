// Prints the sum of 1e8, a million ones and -1e8 by the compensated sum: 1000000 as built with the project flags, and
// not so with -ffast-math (g++ -std=c++20 -O3 -ffast-math -DBOLT_REAL=float -I<pinned program>/include sum_probe.cpp).
#include <cstdio>
#include <vector>
#include "bolt/core/sum.hpp"
[[gnu::noinline]] float comp(const std::vector<float>& t){ bolt::CompensatedSum s; for(float x:t) s+=x; return s.value(); }
int main(){ std::vector<float> c{1e8f}; c.insert(c.end(),1000000,1.0f); c.push_back(-1e8f); std::printf("%.9g\n", (double)comp(c)); }
