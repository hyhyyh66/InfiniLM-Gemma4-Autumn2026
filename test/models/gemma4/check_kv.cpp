#include "gemma4_config.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace infinilm::models::gemma4;

static void check(bool ok) {
    if (!ok) {
        throw std::logic_error("KV step mismatch");
    }
}

static void reject(const KVLayout &layout, size_t layer, uint64_t past, uint64_t count) {
    try {
        plan_step(layout, layer, past, count);
    } catch (const std::out_of_range &) {
        return;
    }
    throw std::logic_error("invalid range accepted");
}

// Use one timestamp per physical row instead of allocating model-sized weights.
// Keep keys and values distinct, and validate against a linear prefix oracle.
static uint64_t exercise(const TextPlan &plan, uint64_t limit, const std::vector<uint64_t> &chunks) {
    const auto layout = plan_kv(plan, limit);
    std::map<uint64_t, std::vector<int64_t>> buffers;
    for (const auto &slot : layout.layers) {
        buffers.try_emplace(slot.key_offset, slot.capacity, -1);
        buffers.try_emplace(slot.value_offset, slot.capacity, -1);
    }
    uint64_t past = 0, iterations = 0;
    while (past < limit) {
        const auto count = std::min(limit - past, chunks.at(iterations % chunks.size()));
        std::vector<KVStep> steps;
        for (size_t i = 0; i < layout.layers.size(); ++i) {
            const auto &l = plan.layers[i];
            auto step = plan_step(layout, i, past, count);
            const auto owner = static_cast<size_t>(l.kv_source);
            const auto &slot = layout.layers.at(owner);
            check(step.producer == owner && step.stride == uint64_t(l.head_dim * l.kv_heads));
            const uint64_t window = l.window ? l.window : limit;
            auto pos = past + 1 > window ? past + 1 - window : 0;
            for (auto span : step.history) {
                check(span.position == pos);
                for (uint64_t t = 0; t < span.count; ++t, ++pos) {
                    auto k = (span.key_offset - slot.key_offset) / step.stride + t;
                    auto v = (span.value_offset - slot.value_offset) / step.stride + t;
                    check(buffers.at(slot.key_offset).at(k) == int64_t(2 * pos));
                    check(buffers.at(slot.value_offset).at(v) == int64_t(2 * pos + 1));
                }
            }
            check(pos == past);
            auto saved = step.writes[0].count + step.writes[1].count;
            check(saved == (owner == i ? std::min(count, window) : 0));
            uint64_t next = (count - saved) * step.stride;
            step.commit([&](uint64_t k, uint64_t v, uint64_t src, uint64_t length) {
                check(src == next && length && length % step.stride == 0);
                check(k >= slot.key_offset && k + length <= slot.value_offset);
                check(v >= slot.value_offset && v + length <= slot.value_offset + slot.capacity * step.stride);
                next += length;
            });
            check(next == count * step.stride);
            steps.push_back(step);
        }
        // Delay writes even if a producer precedes the last reader by many layers.
        for (size_t i = 0; i < steps.size(); ++i) {
            const auto &slot = layout.layers.at(i);
            const auto &step = steps[i];
            for (auto span : step.writes) {
                for (uint64_t t = 0; t < span.count; ++t) {
                    const auto pos = span.position + t;
                    check(pos >= past && pos < past + count);
                    const auto row = pos % slot.capacity;
                    check(span.key_offset + t * step.stride == slot.key_offset + row * step.stride);
                    check(span.value_offset + t * step.stride == slot.value_offset + row * step.stride);
                    buffers.at(slot.key_offset).at(row) = 2 * pos;
                    buffers.at(slot.value_offset).at(row) = 2 * pos + 1;
                }
            }
        }
        past += count;
        ++iterations;
    }
    reject(layout, 0, 0, 0);
    reject(layout, layout.layers.size(), 0, 1);
    reject(layout, 0, limit, 1);
    reject(layout, 0, limit - 1, UINT64_MAX);
    reject(layout, 0, UINT64_MAX, 1);
    return iterations;
}

int main(int argc, char **argv) {
    TextPlan toy{};
    const int windows[] = {1, 8, 0};
    for (int i = 0; i < 6; ++i) {
        toy.layers.push_back({4, 2, 16, windows[i % 3], i % 3, 10000, 1, false});
    }
    for (uint64_t width = 1; width <= 21; ++width) {
        exercise(toy, 97, {width, 1, 3, 7});
    }
    std::cout << "21 synthetic chunk schedules passed\n";
    for (int i = 1; i < argc; ++i) {
        const auto plan = plan_text(nlohmann::json::parse(std::ifstream(argv[i])));
        const auto n = exercise(plan, 2176, {511, 1, 1, 509, 5, 1021, 1, 127});
        const auto m = exercise(plan, 2176, {2048, 128});
        const auto k = exercise(plan, 2176, {2048, 1, 1, 1, 125});
        std::cout << argv[i] << " layers=" << plan.layers.size() << " steps=" << n + m + k << " passed\n";
    }
}
