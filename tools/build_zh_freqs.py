"""Generate `data/zh_freqs.tsv.gz` (Mandarin corpus log10-probabilities) from libime's `zh_CN.lm`.

Some everyday CC-CEDICT compounds (e.g. `你好`, `好朋友`, `尚未`) were split into two
tokens by libime's training tokenizer, leaving their unsplit unigram count near zero
(`-6.19`) even though the 2-token sequence (`你` + `好`) is very common in `zh_CN.lm`
(`wordsScore(nullState, {"你", "好"}) = -4.98 > -2.55 + -2.81 = -5.36`).

Taking `max(singleWordScore(w), max_{w = p1 + p2} wordsScore(nullState, {p1, p2}))`
recovers true corpus phrase probabilities for split compounds while keeping genuine
rare/accidental compounds (`和服` = `-5.82`, `和`+`服` = `-7.01`) low.
"""

from __future__ import annotations

import gzip
import os
import subprocess
import sys
import tempfile


_CPP_DUMPER = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace libime {
using State = std::array<char, 28>;
class LanguageModelBase {
public:
    virtual ~LanguageModelBase() = default;
    float singleWordScore(std::string_view w) const;
    float wordsScore(const State &state, const std::vector<std::string_view> &words) const;
};
class LanguageModel : public LanguageModelBase {
public:
    alignas(16) char pad[512];
    LanguageModel(const char *file);
    ~LanguageModel() override;
    State nullState() const;
    unsigned int index(std::string_view w) const;
};
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    libime::LanguageModel lm(argv[1]);
    alignas(16) libime::State ns = lm.nullState();
    std::string w;
    while (std::getline(std::cin, w)) {
        if (w.empty()) continue;
        unsigned int unk = lm.index("\x01\x02\x03");
        unsigned int idx = lm.index(w);
        float best = (idx != unk) ? lm.singleWordScore(w) : -14.0f;

        // Pure BMP CJK characters are 3 UTF-8 bytes each
        size_t n_cp = w.size() / 3;
        if (w.size() == n_cp * 3 && n_cp >= 2 && n_cp <= 6) {
            bool all_bmp_cjk = true;
            for (size_t b = 0; b < w.size(); b += 3) {
                unsigned char c0 = (unsigned char)w[b];
                if (c0 < 0xE4 || c0 > 0xE9) { all_bmp_cjk = false; break; }
            }
            if (all_bmp_cjk) {
                for (size_t k = 1; k < n_cp; k++) {
                    std::string_view p1(w.data(), k * 3);
                    std::string_view p2(w.data() + k * 3, (n_cp - k) * 3);
                    if (lm.index(p1) != unk && lm.index(p2) != unk) {
                        float bg = lm.wordsScore(ns, {p1, p2});
                        if (bg > best) best = bg;
                    }
                }
            }
        }
        if (best > -13.5f) {
            int cost = (int)std::lround(-best * 100.0f);
            std::cout << w << "\t" << cost << "\n";
        }
    }
    return 0;
}
"""


def _find_libime_so() -> str:
    for cand in (
        "/usr/lib/aarch64-linux-gnu/libIMECore.so.0",
        "/usr/lib/x86_64-linux-gnu/libIMECore.so.0",
        "/usr/lib/libIMECore.so.0",
    ):
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError("libIMECore.so.0 not found")


def main(lm_path: str, gloss_path: str, out_path: str) -> None:
    words: list[str] = []
    seen: set[str] = set()
    with gzip.open(gloss_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            simp = line.split("\t", 1)[0]
            if simp and simp not in seen and all("\u4e00" <= c <= "\u9fff" for c in simp):
                seen.add(simp)
                words.append(simp)

    lib_so = _find_libime_so()
    with tempfile.TemporaryDirectory() as td:
        cpp_path = os.path.join(td, "dump_lm.cpp")
        exe_path = os.path.join(td, "dump_lm")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_DUMPER)
        subprocess.run(
            ["g++", "-O2", "-std=c++17", cpp_path, lib_so, "-o", exe_path],
            check=True,
        )
        res = subprocess.run(
            [exe_path, lm_path],
            input="\n".join(words) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )

    rows = [ln for ln in res.stdout.splitlines() if "\t" in ln]
    tmp_out = f"{out_path}.tmp"
    with gzip.open(tmp_out, "wt", encoding="utf-8", compresslevel=9) as dst:
        for ln in rows:
            dst.write(ln + "\n")
    os.replace(tmp_out, out_path)
    print(
        f"Wrote {len(rows)}/{len(words)} word frequencies to {out_path} "
        f"({os.path.getsize(out_path) / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(os.path.dirname(here), "data")
    default_lm = "/usr/lib/aarch64-linux-gnu/libime/zh_CN.lm"
    lm = sys.argv[1] if len(sys.argv) > 1 else default_lm
    main(
        lm,
        os.path.join(data_dir, "zh_glosses.tsv.gz"),
        os.path.join(data_dir, "zh_freqs.tsv.gz"),
    )
