// lerch_phi with cpp_complex_quad called from several threads at once (and from one): prints how many calls fail and why.
// Usage: thread_check [threads]
#include <boost/math/special_functions/lerch_phi.hpp>
#include <boost/multiprecision/cpp_complex.hpp>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <atomic>
#include <mutex>
#include <set>
#include <string>
namespace mp = boost::multiprecision;
int main(int argc, char** argv)
{
   using C = mp::cpp_complex_quad; using T = C::value_type;
   const int nt = argc > 1 ? std::atoi(argv[1]) : 8;
   std::atomic<int> bad{0}, total{0}; std::mutex m; std::set<std::string> msgs;
   std::vector<std::thread> th;
   for (int t = 0; t < nt; ++t) th.emplace_back([&, t] {
      for (int i = 0; i < 12; ++i)
      {
         try { const C v = boost::math::lerch_phi(C(T(2.0 + 0.01 * i), T(0.3 + 0.1 * t)), C(T(1.5), T(2)), C(T(1.5), T(0))); if (v.real() != v.real()) { ++bad; std::lock_guard<std::mutex> g(m); msgs.insert("NaN returned"); } }
         catch (const std::exception& e) { ++bad; std::lock_guard<std::mutex> g(m); msgs.insert(std::string(e.what()).substr(0, 160)); }
         ++total;
      }
   });
   for (auto& x : th) x.join();
   std::printf("%d threads: %d of %d calls failed\n", nt, bad.load(), total.load());
   for (auto& s : msgs) std::printf("   %s\n", s.c_str());
}
