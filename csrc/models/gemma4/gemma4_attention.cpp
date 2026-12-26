#include "gemma4_config.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace infinilm::models::gemma4 {

KVLayout plan_kv(const TextPlan &plan, uint64_t max_tokens) {
    if (!max_tokens) {
        throw std::invalid_argument("empty sequence capacity");
    }
    KVLayout result{};
    result.max_tokens = max_tokens;
    result.layers.reserve(plan.layers.size());
    for (size_t i = 0; i < plan.layers.size(); ++i) {
        const auto &l = plan.layers[i];
        const auto owner = static_cast<size_t>(l.kv_source);
        if (l.kv_source < 0 || owner > i || l.head_dim <= 0 || l.kv_heads <= 0 || l.window < 0) {
            throw std::invalid_argument("invalid KV geometry");
        }
        if (owner != i) {
            const auto &src = plan.layers.at(owner);
            if (src.window != l.window || src.kv_heads != l.kv_heads || src.head_dim != l.head_dim || src.kv_source != l.kv_source) {
                throw std::invalid_argument("incompatible KV source");
            }
            result.layers.push_back(result.layers.at(owner));
            continue;
        }
        const auto cap = l.window ? std::min(max_tokens, static_cast<uint64_t>(l.window)) : max_tokens;
        const auto remaining = std::numeric_limits<uint64_t>::max() - result.elements;
        if (cap > remaining / 2 / l.kv_heads / l.head_dim) {
            throw std::overflow_error("KV capacity overflow");
        }
        const auto span = cap * l.kv_heads * l.head_dim;
        // K=V shares a projection, but post-RoPE keys and values still need distinct storage.
        result.layers.push_back({result.elements, result.elements + span, cap, owner});
        result.elements += span * 2;
    }
    return result;
}

KVStep plan_step(const KVLayout &layout, size_t layer, uint64_t past, uint64_t count) {
    const auto &slot = layout.layers.at(layer);
    if (!count || past > layout.max_tokens || count > layout.max_tokens - past) {
        throw std::out_of_range("invalid Gemma 4 append range");
    }
    const auto cap = slot.capacity;
    if (!cap || slot.value_offset <= slot.key_offset || slot.value_offset > layout.elements
        || slot.value_offset - slot.key_offset > layout.elements - slot.value_offset
        || (slot.value_offset - slot.key_offset) % cap != 0) {
        throw std::invalid_argument("invalid Gemma 4 KV slot");
    }
    const auto stride = (slot.value_offset - slot.key_offset) / cap;
    KVStep step{slot.producer, stride, past, {}, {}};
    // A contiguous logical interval splits at most once at the ring boundary.
    auto split = [&](auto &spans, uint64_t begin, uint64_t length) {
        const auto start = begin % cap;
        const auto first = std::min(length, cap - start);
        spans[0] = {begin, first, slot.key_offset + start * stride, slot.value_offset + start * stride};
        spans[1] = {begin + first, length - first, slot.key_offset, slot.value_offset};
    };
    // The first query includes itself, so at most cap - 1 old tokens are visible.
    // Later queries use a causal/window mask over history + the entire new chunk.
    const auto retained = std::min(past, cap - 1);
    split(step.history, past - retained, retained);
    if (slot.producer == layer) {
        const auto saved = std::min(count, cap);
        split(step.writes, past + count - saved, saved);
    }
    return step;
}
} // namespace infinilm::models::gemma4
