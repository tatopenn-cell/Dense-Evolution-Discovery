#include <mandelbrot/mandelbrot.h>
#include <mandelbrot/mandelbrot_function_mittag_leffler.h>
#include <mandelbrot/mandelbrot_generator_function.h>

#include <cstdint>
#include <cstdlib>
#include <string>

int main(int, char** argv)
{
   using namespace ckormanyos::mandelbrot;

   const double alpha = std::atof(argv[1]), cx = std::atof(argv[2]), cy = std::atof(argv[3]), half = std::atof(argv[4]);

   using config_type = mandelbrot_config<double, double, static_cast<std::uint_fast32_t>(PIXELS)>;

   const config_type config(cx - half, cx + half, cy - half, cy + half, static_cast<std::uint_fast32_t>(ITERATIONS));

   mandelbrot_generator_function<double, double, mandelbrot_function_mittag_leffler_step, mandelbrot_function_mittag_leffler_escaped>
      function(config, mandelbrot_function_mittag_leffler_step(alpha), mandelbrot_function_mittag_leffler_escaped(alpha));

   color::color_stretch_histogram_method stretches;
   const color::color_functions_bw colors;

   function.generate_mandelbrot_image(argv[5], colors, stretches);
}
