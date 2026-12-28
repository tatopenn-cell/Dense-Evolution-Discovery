#include <atomic>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using cplx = std::complex<double>;

static void normalise(double& x, double& y, long& e) {
  const double a = std::fmax(std::fabs(x), std::fabs(y));
  if (a == 0.0) return;
  int n;
  std::frexp(a, &n);
  x = std::ldexp(x, -n);
  y = std::ldexp(y, -n);
  e += n;
}

static double scaled(double v, long e) { return e < -1100 ? 0.0 : std::ldexp(v, static_cast<int>(e)); }

int main(int argc, char** argv) {
  if (argc != 12) return 1;
  std::FILE* f = std::fopen(argv[1], "rb");
  std::vector<cplx> ref;
  cplx z;
  while (std::fread(&z, sizeof z, 1, f) == 1) ref.push_back(z);
  std::fclose(f);
  const long p = static_cast<long>(ref.size());
  const cplx s(std::atof(argv[2]), std::atof(argv[3]));
  const long es = std::atol(argv[4]);
  const double cx = std::atof(argv[5]), cy = std::atof(argv[6]), half = std::atof(argv[7]);
  const int width = std::atoi(argv[8]), height = std::atoi(argv[9]);
  const long limit = std::atol(argv[10]) * p;
  std::vector<float> out(static_cast<size_t>(width) * height);
  std::atomic<int> next(0);
  auto work = [&]() {
    for (int row = next++; row < height; row = next++) {
      for (int col = 0; col < width; ++col) {
        const double tx = cx + half * (2.0 * (col + 0.5) / width - 1.0);
        const double ty = cy - half * (2.0 * (row + 0.5) / height - 1.0) * height / width;
        const cplx c = s * cplx(tx, ty);
        double ax = c.real(), ay = c.imag();
        long ec = es;
        normalise(ax, ay, ec);
        double wx = 0.0, wy = 0.0, fac = 0.0, ux = ax, uy = ay;
        long e = ec, k = 0;
        fac = scaled(1.0, e);
        float value = -1.0f;
        for (long n = 1; n < limit; ++n) {
          if (k == 0) {
            const double qx = wx * wx - wy * wy, qy = 2.0 * wx * wy;
            const bool zero = wx == 0.0 && wy == 0.0;
            const long ne = zero ? ec : std::max(2 * e, ec);
            wx = scaled(qx, 2 * e - ne) + scaled(ax, ec - ne);
            wy = scaled(qy, 2 * e - ne) + scaled(ay, ec - ne);
            e = ne;
            normalise(wx, wy, e);
            fac = scaled(1.0, e);
            ux = scaled(ax, ec - e);
            uy = scaled(ay, ec - e);
          } else {
            const double tr = 2.0 * ref[k].real() + fac * wx, ti = 2.0 * ref[k].imag() + fac * wy;
            const double nx = tr * wx - ti * wy + ux, ny = tr * wy + ti * wx + uy;
            wx = nx;
            wy = ny;
            const double a = std::fabs(wx) + std::fabs(wy);
            if (a > 1e30 || (a < 1e-30 && a != 0.0)) {
              normalise(wx, wy, e);
              fac = scaled(1.0, e);
              ux = scaled(ax, ec - e);
              uy = scaled(ay, ec - e);
            }
          }
          if (++k == p) k = 0;
          if (e > -1000) {
            const double dx = fac * wx, dy = fac * wy;
            const double fx = ref[k].real() + dx, fy = ref[k].imag() + dy;
            const double m = fx * fx + fy * fy;
            if (m > 1e6) {
              value = static_cast<float>(n + 1 - std::log2(0.5 * std::log(m)));
              break;
            }
            if (k == 0 || m < dx * dx + dy * dy) {
              wx = fx;
              wy = fy;
              e = 0;
              k = 0;
              normalise(wx, wy, e);
              fac = scaled(1.0, e);
              ux = scaled(ax, ec - e);
              uy = scaled(ay, ec - e);
            }
          }
        }
        out[static_cast<size_t>(row) * width + col] = value;
      }
    }
  };
  std::vector<std::thread> pool;
  for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i) pool.emplace_back(work);
  for (auto& t : pool) t.join();
  std::FILE* g = std::fopen(argv[11], "wb");
  std::fwrite(out.data(), sizeof(float), out.size(), g);
  std::fclose(g);
}
