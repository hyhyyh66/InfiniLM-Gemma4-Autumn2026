#include "gemma4_config.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace infinilm::models::gemma4;

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "usage: check_manifest config.json tensor_shapes.json\n";
        return 2;
    }
    try {
        auto config = nlohmann::json::parse(std::ifstream(argv[1]));
        const auto actual = nlohmann::json::parse(std::ifstream(argv[2])).get<Manifest>();
        const auto expected = expected_checkpoint(config);
        validate_checkpoint(expected, actual);
        const auto plan = plan_text(config);
        const auto kv = plan_kv(plan, 2048 + 128);
        size_t global = 0, shared = 0;
        for (size_t i = 0; i < plan.layers.size(); ++i) {
            const auto &l = plan.layers[i];
            global += !l.window;
            shared += l.kv_source != static_cast<int64_t>(i);
            if (l.kv_source > static_cast<int64_t>(i) || plan.layers.at(l.kv_source).window != l.window) {
                throw std::logic_error("KV source mismatch");
            }
            const auto &slot = kv.layers.at(i);
            if (slot.key_offset != kv.layers.at(l.kv_source).key_offset || slot.key_offset >= slot.value_offset) {
                throw std::logic_error("invalid KV offset");
            }
        }
        std::cout << "layers=" << plan.layers.size() << " full=" << global << " shared=" << shared
                  << " ple=" << plan.ple_dim << " matching tensors=" << expected.size()
                  << " planned_BF16_KV_bytes=" << kv.elements * 2 << "\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
