#include "gemma4_config.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace infinilm::models::gemma4;

// Offline byte movement test. Weight rows stand in for token rows; no inference.
int main(int argc, char **argv) {
    if (argc != 2) {
        return 2;
    }
    const auto plan = plan_text(nlohmann::json::parse(std::ifstream(argv[1])));
    constexpr uint64_t tokens = 1536;
    const auto layout = plan_kv(plan, tokens);
    auto owner = plan.layers.at(0).kv_source;
    for (const auto &layer : plan.layers) {
        if (layer.window && layer.kv_source > owner) {
            owner = layer.kv_source;
        }
    }
    const auto stride = plan_step(layout, owner, 0, 1).stride;
    if (stride != 256 || layout.layers.at(owner).capacity != 512 || layout.elements > (1ULL << 25)) {
        throw std::runtime_error("expected E2B geometry");
    }
    std::vector<uint16_t> key(tokens * stride), value(tokens * stride), cache(layout.elements);
    for (auto tensor : {&key, &value}) {
        if (!std::cin.read(reinterpret_cast<char *>(tensor->data()), tensor->size() * sizeof(uint16_t))) {
            throw std::runtime_error("short BF16 fixture");
        }
    }
    if (key == value) {
        throw std::runtime_error("fixture cannot distinguish K/V");
    }
    uint64_t past = 0, readers = 0, copied = 0;
    for (uint64_t count : {511, 1, 1, 255, 512, 255, 1}) {
        for (size_t i = 0; i < plan.layers.size(); ++i) {
            if (plan.layers[i].kv_source != owner) {
                continue;
            }
            const auto step = plan_step(layout, i, past, count);
            uint64_t position = past > 511 ? past - 511 : 0;
            for (auto s : step.history) {
                auto begin = position * stride;
                auto end = begin + s.count * stride;
                if (s.position != position || !std::equal(key.begin() + begin, key.begin() + end, cache.begin() + s.key_offset)
                    || !std::equal(value.begin() + begin, value.begin() + end, cache.begin() + s.value_offset)) {
                    throw std::logic_error("cache payload mismatch");
                }
                position += s.count;
            }
            if (position != past) {
                throw std::logic_error("incomplete history");
            }
            ++readers;
        }
        auto op = plan_step(layout, owner, past, count);
        op.commit([&](uint64_t k, uint64_t v, uint64_t source, uint64_t length) {
            const auto offset = past * stride + source;
            std::copy_n(key.begin() + offset, length, cache.begin() + k);
            std::copy_n(value.begin() + offset, length, cache.begin() + v);
            copied += 2 * length * sizeof(uint16_t);
        });
        past += count;
    }
    if (past != tokens || copied != tokens * stride * 4 || readers <= 7) {
        throw std::logic_error("missing shared layer or invalid copy count");
    }
    std::cout << "E2B producer=" << owner << " layer visits=" << readers << " BF16 bytes copied=" << copied << " passed\n";
}
