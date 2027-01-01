"""Step 5 of docs/double_limb.md: builds cause.cpp against copies of cpp_double_fp.hpp that differ only in the argument checks.

Usage: python cause.py <multiprecision clone at commit 0ced0a0> [compiler command]
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

here = pathlib.Path(__file__).resolve().parent
source = pathlib.Path(sys.argv[1]).resolve() / 'include'
compiler = sys.argv[2:] or ['g++']


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    shutil.copytree(source, tmp / 'include')
    header = tmp / 'include' / 'boost' / 'multiprecision' / 'cpp_double_fp.hpp'
    merged = header.read_text(encoding='utf-8')
    normal = replace(merged, 'return (cpp_df_qf_detail::ccmath::fpclassify(a) == FP_NORMAL);', 'return std::isnormal(a);')
    a = normal.index('static constexpr auto is_in_safe_range')
    b = normal.index('constexpr auto add_limb', a)
    both = normal[:a] + normal[a:b].replace('cpp_df_qf_detail::ccmath::fabs(a)', 'std::fabs(a)') + normal[b:]
    every = both
    for name in ('fabs', 'isinf', 'isnan'):
        every = every.replace('cpp_df_qf_detail::ccmath::' + name, 'std::' + name)
    probe = (here / 'cause.cpp').read_text(encoding='utf-8')
    positive = replace(probe, '(sign(rng) ? -1 : 1) * ', '')
    for name, text, code in (('as merged, random signs', merged, probe), ('as merged, all positive', merged, positive),
                             ('std::isnormal', normal, probe), ('std::isnormal and std::fabs', both, probe),
                             ('std functions in the whole header', every, probe)):
        header.write_text(text, encoding='utf-8')
        (tmp / 'probe.cpp').write_text(code, encoding='utf-8')
        subprocess.run(compiler + ['-std=c++17', '-O3', '-march=native', '-ffp-contract=off', '-DBOOST_MP_STANDALONE', '-I' + str(tmp / 'include'),
                                   '-I' + str(here), str(tmp / 'probe.cpp'), '-o', str(tmp / 'probe.exe')], check=True)
        print('=====', name, flush=True)
        subprocess.run([str(tmp / 'probe.exe')], check=True)
