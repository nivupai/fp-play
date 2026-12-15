// Verilator testbench of the MXFP4 block dot-product unit. Every expected
// value comes from the vector file written by the Rust runtime's bit-exact
// reference (`fp-play-runtime hw-vectors`); this file computes nothing.
//
// Usage: mxfp4_sim <vectors.txt> [failures.txt]
// Prints "cases <n> mismatches <m>" and exits non-zero on any mismatch.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include "Vmxfp4_dot_unit.h"
#include "verilated.h"

namespace {

// 32 hex digits, element 31 first, into four 32-bit words (word 0 lowest).
void load_block(const std::string& hex, VlWide<4>& bus) {
    for (int word = 0; word < 4; ++word) {
        bus[word] = static_cast<uint32_t>(std::stoul(hex.substr(24 - 8 * word, 8), nullptr, 16));
    }
}

int64_t sign_extend(uint64_t value, int bits) {
    const uint64_t sign = 1ULL << (bits - 1);
    return static_cast<int64_t>((value ^ sign) - sign);
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    if (argc < 2) {
        std::cerr << "usage: mxfp4_sim <vectors.txt> [failures.txt]\n";
        return 2;
    }
    std::ifstream vectors(argv[1]);
    if (!vectors) {
        std::cerr << "cannot read " << argv[1] << "\n";
        return 2;
    }
    std::ofstream failures;
    if (argc > 2) failures.open(argv[2]);
    auto dut = std::make_unique<Vmxfp4_dot_unit>();
    const uint64_t mask = (1ULL << 48) - 1;
    long cases = 0, mismatches = 0;
    std::string line;
    while (std::getline(vectors, line)) {
        if (line.empty()) continue;
        std::istringstream fields(line);
        std::string w, x, ws, xs, acc_in, acc_out;
        long dot, exponent;
        int nan, overflow, inexact;
        if (!(fields >> w >> x >> ws >> xs >> acc_in >> dot >> exponent >> nan >> acc_out >> overflow >> inexact) ||
            w.size() != 32 || x.size() != 32) {
            std::cerr << "malformed vector: " << line << "\n";
            return 2;
        }
        load_block(w, dut->w);
        load_block(x, dut->x);
        dut->w_scale = static_cast<uint8_t>(std::stoul(ws, nullptr, 16));
        dut->x_scale = static_cast<uint8_t>(std::stoul(xs, nullptr, 16));
        dut->acc_in = std::stoull(acc_in, nullptr, 16);
        dut->eval();
        ++cases;
        const long got_dot = sign_extend(dut->dot_quarters, 14);
        const long got_exponent = sign_extend(dut->exponent, 10);
        bool ok = got_dot == dot && dut->is_nan == nan;
        if (!nan) ok = ok && got_exponent == exponent;
        ok = ok && (dut->acc_out & mask) == std::stoull(acc_out, nullptr, 16) && dut->overflow == overflow &&
             dut->inexact == inexact;
        if (!ok) {
            ++mismatches;
            if (failures.is_open() && mismatches <= 50) {
                char got[64];
                std::snprintf(got, sizeof got, "%012llx", static_cast<unsigned long long>(dut->acc_out & mask));
                failures << line << " | got " << got_dot << " " << got_exponent << " " << int(dut->is_nan) << " "
                         << got << " " << int(dut->overflow) << " " << int(dut->inexact) << "\n";
            }
        }
    }
    std::cout << "cases " << cases << " mismatches " << mismatches << "\n";
    return mismatches == 0 && cases > 0 ? 0 : 1;
}
