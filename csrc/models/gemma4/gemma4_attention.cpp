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
    result.layers.reserve(plan.layers.size());
    for (size_t i = 0; i < plan.layers.size(); ++i) {
        const auto &l = plan.layers[i];
        const auto owner = static_cast<size_t>(l.kv_source);
        if (owner > i || l.head_dim <= 0 || l.kv_heads <= 0 || l.window < 0) {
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
        result.layers.push_back({result.elements, result.elements + span, cap});
        result.elements += span * 2;
    }
    return result;
}
} // namespace infinilm::models::gemma4
