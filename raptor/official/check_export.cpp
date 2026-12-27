// Reads the binary stream prepared by check_export.py in a second Docker container.
#include <cmath>
#include <cstdio>
#include "policy.hpp"

struct Error {
    double total = 0.0, maximum = 0.0;
    int count = 0;
    bool add(float a, float b) {
        const double diff = std::fabs(double(a) - double(b));
        if (!std::isfinite(diff)) { return false; }
        if (diff > maximum) { maximum = diff; }
        total += diff;
        ++count;
        return true;
    }
};

int main() {
    static_assert(cf_policy::observation_size == 22, "Expected RAPTOR inputs");
    static_assert(cf_policy::hidden_size == 16, "Expected 16 hidden units");
    Error actions, states;
    float h[16], raw[4], row[42];
    for (int seq = 0; seq < 4; ++seq) {
        cf_policy::reset(h);
        for (int t = 0; t < 500; ++t) {
            if (std::fread(row, sizeof(float), 42, stdin) != 42) { return 2; }
            cf_policy::step(row, h, raw);
            for (int i = 0; i < 16; ++i) {
                if (!states.add(h[i],row[22+i])) { return 3; }
            }
            for (int i = 0; i < 4; ++i) {
                if (!actions.add(raw[i],row[38+i])) { return 4; }
            }
        }
    }
    char tensors[65] = {}, header[65] = {};
    if (std::fread(tensors, 1, 64, stdin) != 64 || std::fread(header, 1, 64, stdin) != 64 ||
        std::fgetc(stdin) != EOF) { return 5; }
    std::printf("{\n  \"compiler\": \"%s\", \"sequences\": 4, \"steps\": 500,\n"
                "  \"tensor_sha256\": \"%s\",\n  \"header_sha256\": \"%s\",\n"
                "  \"action\": {\"count\": %d, \"mean\": %.10g, \"maximum\": %.10g},\n"
                "  \"hidden\": {\"count\": %d, \"mean\": %.10g, \"maximum\": %.10g}\n}\n",
                __VERSION__, tensors, header, actions.count, actions.total / actions.count, actions.maximum,
                states.count, states.total / states.count, states.maximum);
    return actions.maximum < 1.e-5 && states.maximum < 1.e-5 ? 0 : 1;
}
