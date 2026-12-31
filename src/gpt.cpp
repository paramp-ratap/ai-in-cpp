#include "gpt.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace gpt {
namespace {

constexpr float epsilon = 1e-5f;
constexpr float gelu_scale = 0.7978845608f;
constexpr float gelu_cubic = 0.044715f;
constexpr std::array<char, 8> magic{'G', 'P', 'T', '3', 'C', 'P', 'P', '1'};
constexpr auto header_bytes = magic.size() + 6 * sizeof(std::uint32_t) + sizeof(std::uint64_t);
enum BlockTensor : std::size_t {
    attention_scale, attention_bias, qkv_weight, qkv_bias, attention_out, attention_out_bias,
    feedforward_scale, feedforward_bias, feedforward_in, feedforward_in_bias,
    feedforward_out, feedforward_out_bias, block_tensors
};
enum class QueryAxis { none, row, column };

bool compatible_growth(const Config& compact, const Config& wide) {
    return wide.vocab == compact.vocab && wide.context >= compact.context &&
        wide.local_window == compact.local_window && wide.layers >= compact.layers &&
        wide.heads % compact.heads == 0 &&
        (wide.width / wide.heads) % (compact.width / compact.heads) == 0;
}

// Settings shared by widening and folding. Maps run from wide to compact indices.
template<class Visit>
void tied_tensors(const Config& compact, const Config& wide, Visit visit) {
    const auto d = wide.width;
    const auto h = wide.width / wide.heads;
    const auto small_head = compact.width / compact.heads;
    const auto share = static_cast<float>(compact.width) / static_cast<float>(d);
    const auto query = std::sqrt(static_cast<float>(small_head) / static_cast<float>(h));
    using Indices = std::span<const std::size_t>;
    std::vector<std::size_t> channels(d), qkv(3 * d), hidden(4 * d);
    for (std::size_t i = 0; i < channels.size(); ++i)
        channels[i] = (i / h % compact.heads) * small_head + i % h % small_head;
    for (std::size_t i = 0; i < qkv.size(); ++i)
        qkv[i] = i / d * compact.width + channels[i % d];
    for (std::size_t i = 0; i < hidden.size(); ++i)
        hidden[i] = i % (4 * compact.width);

    const auto tensor = [&](std::size_t from, std::size_t to, Indices rows, Indices cols,
                            float factor = 1.0f, QueryAxis axis = QueryAxis::none) {
        visit(from, to, rows, cols, factor, axis, query);
    };
    tensor(0, 0, {}, channels);
    tensor(1, 1, {}, channels);
    std::size_t i = 2;
    for (std::size_t layer = 0; layer < compact.layers; ++layer, i += block_tensors) {
        tensor(i + attention_scale, i + attention_scale, {}, channels);
        tensor(i + attention_bias, i + attention_bias, {}, channels);
        tensor(i + qkv_weight, i + qkv_weight, qkv, channels, share, QueryAxis::row);
        tensor(i + qkv_bias, i + qkv_bias, {}, qkv, 1.0f, QueryAxis::column);
        tensor(i + attention_out, i + attention_out, channels, channels, share);
        tensor(i + attention_out_bias, i + attention_out_bias, {}, channels);
        tensor(i + feedforward_scale, i + feedforward_scale, {}, channels);
        tensor(i + feedforward_bias, i + feedforward_bias, {}, channels);
        tensor(i + feedforward_in, i + feedforward_in, hidden, channels, share);
        tensor(i + feedforward_in_bias, i + feedforward_in_bias, {}, hidden);
        tensor(i + feedforward_out, i + feedforward_out, channels, hidden, share);
        tensor(i + feedforward_out_bias, i + feedforward_out_bias, {}, channels);
    }
    // Compensate for repeated channels in the output projection with tied embeddings.
    const auto final = 2 + block_tensors * wide.layers;
    tensor(i, final, {}, channels, share);
    tensor(i + 1, final + 1, {}, channels, share);
}

float query_factor(QueryAxis axis, float factor, std::size_t row, std::size_t col, std::size_t width) {
    return ((axis == QueryAxis::row && row < width) || (axis == QueryAxis::column && col < width))
        ? factor : 1.0f;
}
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4
              && std::numeric_limits<float>::is_iec559);

void write(std::ostream& file, const void* data, std::size_t size) {
    file.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    if (!file) throw std::runtime_error("could not write checkpoint");
}

// Optional LP64 CBLAS for the CPU training path. Inference keeps its
// original accumulation order and builds without BLAS keep the fallback.
using Gemm = void (*)(int, int, int, int, int, int, float, const float*, int,
                      const float*, int, float, float*, int);
constexpr int row_major = 101;
constexpr int no_transpose = 111;
constexpr int transpose = 112;

Gemm training_gemm() {
#ifdef _WIN32
    static const auto backend = []() -> Gemm {
        const auto* path = _wgetenv(L"GPT3_CPU_BLAS");
        if (!path || !*path) return nullptr;
        const auto library = LoadLibraryExW(path, nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!library) throw std::runtime_error("could not load GPT3_CPU_BLAS");
        auto symbol = GetProcAddress(library, "cblas_sgemm");
        if (!symbol) symbol = GetProcAddress(library, "scipy_cblas_sgemm");
        if (!symbol) {
            FreeLibrary(library);
            throw std::runtime_error("GPT3_CPU_BLAS must export LP64 cblas_sgemm");
        }
        // The library stays loaded while the process uses its function pointer.
        return std::bit_cast<Gemm>(symbol);
    }();
    return backend;
#else
    return nullptr;
#endif
}

void read(std::istream& file, void* data, std::size_t size) {
    file.read(static_cast<char*>(data), static_cast<std::streamsize>(size));
    if (!file) throw std::runtime_error("could not read checkpoint");
}

} // namespace

void Config::validate() const {
    if (vocab < 2 || vocab > 1000000 || context == 0 || context > 8192 ||
        layers == 0 || layers > 256 || width == 0 || width > 32768 ||
        heads == 0 || width % heads != 0 || local_window == 0 || local_window > context) {
        throw std::invalid_argument("invalid model dimensions or attention window");
    }
}

std::uint64_t Config::parameters() const {
    validate();
    const std::uint64_t d = width;
    return (vocab + context) * d + layers * (12 * d * d + 13 * d) + 2 * d;
}

Model::Tensor::Tensor(std::size_t r, std::size_t c, float value)
    : rows(r), cols(c), data(r * c, value) {}

void Model::Tensor::enable_grad() {
    grad.assign(data.size(), 0);
}

struct Model::Graph {
    explicit Graph(bool training) : training(training) {}

    bool training;
    std::deque<Tensor> activations;
    std::vector<std::function<void()>> backward_ops;

    Tensor& tensor(std::size_t rows, std::size_t cols) {
        auto& result = activations.emplace_back(rows, cols);
        if (training) result.enable_grad();
        return result;
    }

    void backward() {
        for (auto op = backward_ops.rbegin(); op != backward_ops.rend(); ++op) (*op)();
    }

    Tensor& embeddings(Tensor& token, Tensor& position, std::span<const Token> ids) {
        const auto d = token.cols;
        auto& out = tensor(ids.size(), d);
        for (std::size_t t = 0; t < ids.size(); ++t) {
            for (std::size_t i = 0; i < d; ++i)
                out.data[t * d + i] = token.data[ids[t] * d + i] + position.data[t * d + i];
        }
        if (training) backward_ops.emplace_back([&token, &position, &out, ids, d] {
            for (std::size_t t = 0; t < ids.size(); ++t) {
                for (std::size_t i = 0; i < d; ++i) {
                    const float grad = out.grad[t * d + i];
                    token.grad[ids[t] * d + i] += grad;
                    position.grad[t * d + i] += grad;
                }
            }
        });
        return out;
    }

    // A weight row holds the coefficients for one output channel.
    Tensor& linear(Tensor& in, Tensor& weight, Tensor* bias = nullptr, bool last_only = false) {
        const auto input_width = in.cols;
        const auto output_width = weight.rows;
        // Only the final token needs vocabulary logits during generation.
        const std::size_t offset = last_only ? in.rows - 1 : 0;
        auto& out = tensor(in.rows - offset, output_width);
        const auto gemm = training ? training_gemm() : nullptr;
        if (gemm) {
            const int rows = static_cast<int>(out.rows);
            const int inputs = static_cast<int>(input_width);
            const int outputs = static_cast<int>(output_width);
            gemm(row_major, no_transpose, transpose, rows, outputs, inputs, 1.0f,
                 in.data.data() + offset * input_width, inputs, weight.data.data(), inputs,
                 0.0f, out.data.data(), outputs);
            if (bias) {
                for (std::size_t t = 0; t < out.rows; ++t)
                    for (std::size_t j = 0; j < output_width; ++j)
                        out.data[t * output_width + j] += bias->data[j];
            }
        } else {
            for (std::size_t t = 0; t < out.rows; ++t) {
                const float* row = &in.data[(t + offset) * input_width];
                for (std::size_t j = 0; j < output_width; ++j) {
                    const float* coefficients = &weight.data[j * input_width];
                    float sum = 0;
                    for (std::size_t i = 0; i < input_width; ++i) sum += row[i] * coefficients[i];
                    out.data[t * output_width + j] = sum + (bias ? bias->data[j] : 0);
                }
            }
        }
        if (training) backward_ops.emplace_back([&in, &weight, &out, bias, input_width, output_width, offset, gemm] {
            if (gemm) {
                const int rows = static_cast<int>(out.rows);
                const int inputs = static_cast<int>(input_width);
                const int outputs = static_cast<int>(output_width);
                gemm(row_major, no_transpose, no_transpose, rows, inputs, outputs, 1.0f,
                     out.grad.data(), outputs, weight.data.data(), inputs, 1.0f,
                     in.grad.data() + offset * input_width, inputs);
                gemm(row_major, transpose, no_transpose, outputs, inputs, rows, 1.0f,
                     out.grad.data(), outputs, in.data.data() + offset * input_width, inputs,
                     1.0f, weight.grad.data(), inputs);
                if (bias) {
                    for (std::size_t t = 0; t < out.rows; ++t)
                        for (std::size_t j = 0; j < output_width; ++j)
                            bias->grad[j] += out.grad[t * output_width + j];
                }
                return;
            }
            for (std::size_t t = 0; t < out.rows; ++t) {
                for (std::size_t j = 0; j < output_width; ++j) {
                    const float grad = out.grad[t * output_width + j];
                    if (bias) bias->grad[j] += grad;
                    for (std::size_t i = 0; i < input_width; ++i) {
                        in.grad[(t + offset) * input_width + i] += grad * weight.data[j * input_width + i];
                        weight.grad[j * input_width + i] += grad * in.data[(t + offset) * input_width + i];
                    }
                }
            }
        });
        return out;
    }

    Tensor& normalize(Tensor& in, Tensor& scale, Tensor& bias) {
        const auto d = in.cols;
        auto& out = tensor(in.rows, d);
        std::vector<float> inverse(in.rows);
        std::vector<float> standard(training ? in.data.size() : 0);
        for (std::size_t t = 0; t < in.rows; ++t) {
            const auto start = t * d;
            const float* row = &in.data[start];
            const float mean = std::accumulate(row, row + d, 0.0f) / static_cast<float>(d);
            float square = 0;
            for (std::size_t i = 0; i < d; ++i) square += (row[i] - mean) * (row[i] - mean);
            inverse[t] = 1 / std::sqrt(square / static_cast<float>(d) + epsilon);
            for (std::size_t i = 0; i < d; ++i) {
                const float centered = (row[i] - mean) * inverse[t];
                out.data[start + i] = centered * scale.data[i] + bias.data[i];
                if (training) standard[start + i] = centered;
            }
        }
        if (training) backward_ops.emplace_back([&in, &scale, &bias, &out, d,
                                                 inverse = std::move(inverse), standard = std::move(standard)] {
            for (std::size_t t = 0; t < in.rows; ++t) {
                const auto start = t * d;
                float sum = 0;
                float projected = 0;
                for (std::size_t i = 0; i < d; ++i) {
                    const float grad = out.grad[start + i];
                    const float centered = standard[start + i];
                    bias.grad[i] += grad;
                    scale.grad[i] += grad * centered;
                    sum += grad * scale.data[i];
                    projected += grad * scale.data[i] * centered;
                }
                for (std::size_t i = 0; i < d; ++i) {
                    in.grad[start + i] += inverse[t] * (out.grad[start + i] * scale.data[i]
                        - (sum + standard[start + i] * projected) / static_cast<float>(d));
                }
            }
        });
        return out;
    }

    Tensor& add(Tensor& first, Tensor& second) {
        auto& out = tensor(first.rows, first.cols);
        for (std::size_t i = 0; i < out.data.size(); ++i)
            out.data[i] = first.data[i] + second.data[i];
        if (training) backward_ops.emplace_back([&first, &second, &out] {
            for (std::size_t i = 0; i < out.grad.size(); ++i) {
                first.grad[i] += out.grad[i];
                second.grad[i] += out.grad[i];
            }
        });
        return out;
    }

    Tensor& gelu(Tensor& in) {
        auto& out = tensor(in.rows, in.cols);
        std::vector<float> derivative(training ? in.data.size() : 0);
        for (std::size_t i = 0; i < in.data.size(); ++i) {
            const float x = in.data[i];
            const float tanh_value = std::tanh(gelu_scale * x * (1 + gelu_cubic * x * x));
            out.data[i] = 0.5f * x * (1 + tanh_value);
            if (training) derivative[i] = 0.5f * (1 + tanh_value) + 0.5f * x *
                (1 - tanh_value * tanh_value) * gelu_scale * (1 + 3 * gelu_cubic * x * x);
        }
        if (training) backward_ops.emplace_back([&in, &out, derivative = std::move(derivative)] {
            for (std::size_t i = 0; i < in.data.size(); ++i) in.grad[i] += out.grad[i] * derivative[i];
        });
        return out;
    }

    Tensor& attention(Tensor& qkv, std::size_t heads, std::size_t window) {
        const auto d = qkv.cols / 3;
        const auto head_width = d / heads;
        const float scale = 1 / std::sqrt(static_cast<float>(head_width));
        const auto length = qkv.rows;
        window = std::min(length, window);
        auto& out = tensor(length, d);
        std::vector<float> scores(window);
        // Store only the causal band, including the query token itself.
        std::vector<float> probabilities(training ? length * heads * window : 0);
        for (std::size_t t = 0; t < length; ++t) {
            const auto count = std::min(t + 1, window);
            const auto first = t + 1 - count;
            for (std::size_t h = 0; h < heads; ++h) {
                const auto channel = h * head_width;
                const float* query = &qkv.data[t * qkv.cols + channel];
                for (std::size_t s = 0; s < count; ++s) {
                    const float* key = &qkv.data[(first + s) * qkv.cols + d + channel];
                    scores[s] = scale * std::inner_product(query, query + head_width, key, 0.0f);
                }
                const float maximum = *std::max_element(scores.begin(), scores.begin() + count);
                float total = 0;
                for (std::size_t s = 0; s < count; ++s) {
                    scores[s] = std::exp(scores[s] - maximum);
                    total += scores[s];
                }
                for (std::size_t s = 0; s < count; ++s) {
                    const float probability = scores[s] / total;
                    if (training) probabilities[(t * heads + h) * window + s] = probability;
                    const float* value = &qkv.data[(first + s) * qkv.cols + 2 * d + channel];
                    for (std::size_t i = 0; i < head_width; ++i)
                        out.data[t * d + channel + i] += probability * value[i];
                }
            }
        }
        if (training) backward_ops.emplace_back([&qkv, &out, heads, window, d, head_width, scale,
                                                 probabilities = std::move(probabilities)] {
            for (std::size_t t = 0; t < qkv.rows; ++t) {
                const auto count = std::min(t + 1, window);
                const auto first = t + 1 - count;
                for (std::size_t h = 0; h < heads; ++h) {
                    const auto channel = h * head_width;
                    const auto q = t * qkv.cols + channel;
                    const auto row = t * d + channel;
                    const float* grad = &out.grad[row];
                    const float average = std::inner_product(grad, grad + head_width, &out.data[row], 0.0f);
                    for (std::size_t s = 0; s < count; ++s) {
                        const auto k = (first + s) * qkv.cols + d + channel;
                        const auto v = k + d;
                        const float p = probabilities[(t * heads + h) * window + s];
                        const float value_grad = std::inner_product(grad, grad + head_width, &qkv.data[v], 0.0f);
                        const float score_grad = scale * p * (value_grad - average);
                        for (std::size_t i = 0; i < head_width; ++i) {
                            qkv.grad[v + i] += p * grad[i];
                            qkv.grad[q + i] += score_grad * qkv.data[k + i];
                            qkv.grad[k + i] += score_grad * qkv.data[q + i];
                        }
                    }
                }
            }
        });
        return out;
    }
};

Model::Model(Config config, std::uint32_t seed) : Model(config) {
    std::mt19937 random(seed);
    initialize(&random, config.layers);
}

Model::Model(Config config) : config_(config) {
    config_.validate();
}

void Model::initialize(std::mt19937* random, std::size_t active_layers) {
    const auto& config = config_;
    weights_.reserve(4 + block_tensors * config.layers);
    identity_layers_.resize(config.layers);
    std::normal_distribution<float> normal(0, 1);
    auto add = [&](std::size_t rows, std::size_t columns, float constant, float deviation = 0) {
        auto& tensor = weights_.emplace_back(rows, columns, constant);
        if (random && deviation != 0)
            for (float& value : tensor.data) value = normal(*random) * deviation;
    };
    const auto d = config.width;
    const float residual_deviation = 0.02f / std::sqrt(2.0f * config.layers);
    add(config.vocab, d, 0, 0.02f);
    add(config.context, d, 0, 0.01f);
    for (std::size_t layer = 0; layer < config.layers; ++layer) {
        const bool identity = layer >= active_layers;
        identity_layers_[layer] = identity;
        const float output_deviation = identity ? 0.0f : residual_deviation;
        add(1, d, 1);
        add(1, d, 0);
        add(3 * d, d, 0, 0.02f);
        add(1, 3 * d, 0);
        add(d, d, 0, output_deviation);
        add(1, d, 0);
        add(1, d, 1);
        add(1, d, 0);
        add(4 * d, d, 0, 0.02f);
        add(1, 4 * d, 0);
        add(d, 4 * d, 0, output_deviation);
        add(1, d, 0);
    }
    add(1, d, 1);
    add(1, d, 0);
}

void Model::find_identity_layers() {
    const auto zero = [](const Tensor& tensor) {
        return std::all_of(tensor.data.begin(), tensor.data.end(), [](float value) { return value == 0; });
    };
    for (std::size_t layer = 0, i = 2; layer < config_.layers; ++layer, i += block_tensors) {
        identity_layers_[layer] = zero(weights_[i + attention_out_bias]) &&
            zero(weights_[i + feedforward_out_bias]) &&
            zero(weights_[i + attention_out]) && zero(weights_[i + feedforward_out]);
    }
}

Model Model::grow(Config target, std::uint32_t seed) const {
    target.validate();
    if (!compatible_growth(config_, target) ||
        (target.width == config_.width && target.layers == config_.layers))
        throw std::invalid_argument("growth requires a larger model with compatible heads, vocabulary and context");

    Model expanded(target);
    std::mt19937 random(seed);
    expanded.initialize(&random, config_.layers);
    expanded.update_tied(*this);
    return expanded;
}

void Model::update_tied(const Model& compact) {
    if (!compatible_growth(compact.config_, config_))
        throw std::invalid_argument("incompatible dimensions for updating tied weights");
    // Replicas share the original contribution to a dot product. Rows beyond
    // the original position table retain their initialization.
    tied_tensors(compact.config_, config_, [&](std::size_t from, std::size_t to,
                  std::span<const std::size_t> rows, std::span<const std::size_t> columns,
                  float factor, QueryAxis axis, float query) {
        const auto& source = compact.weights_[from];
        auto& destination = weights_[to];
        const auto row_count = rows.empty() ? source.rows : rows.size();
        for (std::size_t row = 0; row < row_count; ++row) {
            const auto offset = (rows.empty() ? row : rows[row]) * source.cols;
            for (std::size_t col = 0; col < columns.size(); ++col)
                destination.data[row * destination.cols + col] =
                    (factor * source.data[offset + columns[col]]) * query_factor(axis, query, row, col, config_.width);
        }
    });
    // Moment tensors from a different parameterization cannot resume dense AdamW.
    steps_ = 0;
    optimizer_.clear();
    find_identity_layers();
}

Model Model::fold_tied(std::uint32_t width, std::uint32_t heads, std::uint32_t layers) const {
    std::uint32_t active = 1;
    for (std::uint32_t layer = 0; layer < config_.layers; ++layer)
        if (!identity_layers_[layer]) active = layer + 1;
    Config target = config_;
    target.width = width;
    target.heads = heads;
    target.layers = layers == 0 ? active : layers;
    target.validate();
    if (target.layers < active || !compatible_growth(target, config_))
        throw std::invalid_argument("tied dimensions cannot represent all active blocks in this checkpoint");

    Model compact(target);
    compact.initialize(nullptr, target.layers);
    const auto representatives = [](std::span<const std::size_t> map, std::size_t count) {
        std::vector<std::size_t> indices(count);
        std::iota(indices.begin(), indices.end(), 0);
        for (std::size_t i = map.size(); i-- > 0;) indices[map[i]] = i;
        return indices;
    };
    tied_tensors(target, config_, [&](std::size_t to, std::size_t from,
                  std::span<const std::size_t> rows, std::span<const std::size_t> columns,
                  float factor, QueryAxis axis, float query) {
        const auto& source = weights_[from];
        auto& destination = compact.weights_[to];
        const bool dormant = from >= 2 && from < 2 + block_tensors * config_.layers &&
            identity_layers_[(from - 2) / block_tensors];
        const auto row_index = representatives(rows, destination.rows);
        const auto column_index = representatives(columns, destination.cols);
        // An identity block can start training from a slice of its existing
        // random weights. Its zero residual projections preserve inference.
        for (std::size_t r = 0; r < destination.rows; ++r) {
            const auto row = row_index[r];
            for (std::size_t c = 0; c < destination.cols; ++c) {
                const auto col = column_index[c];
                float value = source.data[row * source.cols + col];
                if (!dormant) value = value / query_factor(axis, query, row, col, config_.width) / factor;
                destination.data[r * destination.cols + c] = value;
            }
        }
        if (dormant) return;
        for (std::size_t row = 0; row < source.rows; ++row) {
            const auto offset = (rows.empty() ? row : rows[row]) * destination.cols;
            for (std::size_t col = 0; col < source.cols; ++col) {
                const float value = source.data[row * source.cols + col];
                const float expected = (factor * destination.data[offset + columns[col]]) *
                    query_factor(axis, query, row, col, config_.width);
                const float tolerance = 8 * std::numeric_limits<float>::epsilon() * std::abs(value);
                if (!std::isfinite(value) || std::abs(value - expected) > tolerance)
                    throw std::invalid_argument("checkpoint weights do not share the requested tied dimensions");
            }
        }
    });
    compact.find_identity_layers();
    return compact;
}

void Model::check_tokens(std::span<const Token> inputs) const {
    if (inputs.empty() || inputs.size() > config_.context)
        throw std::invalid_argument("sequence length is outside the model context");
    for (const auto token : inputs)
        if (token >= config_.vocab) throw std::invalid_argument("token is outside the vocabulary");
}

Model::Tensor& Model::forward(Graph& graph, std::span<const Token> inputs) {
    Tensor* hidden = &graph.embeddings(weights_[0], weights_[1], inputs);
    std::size_t i = 2;
    for (std::size_t layer = 0; layer < config_.layers; ++layer, i += block_tensors) {
        if (!graph.training && identity_layers_[layer]) continue;
        auto& normalized = graph.normalize(*hidden, weights_[i + attention_scale], weights_[i + attention_bias]);
        auto& qkv = graph.linear(normalized, weights_[i + qkv_weight], &weights_[i + qkv_bias]);
        const auto window = layer % 2 == 0 ? config_.context : config_.local_window;
        auto& attention = graph.attention(qkv, config_.heads, window);
        auto& projected = graph.linear(attention, weights_[i + attention_out], &weights_[i + attention_out_bias]);
        auto& residual = graph.add(*hidden, projected);
        auto& mlp_input = graph.normalize(residual, weights_[i + feedforward_scale], weights_[i + feedforward_bias]);
        auto& expanded = graph.linear(mlp_input, weights_[i + feedforward_in], &weights_[i + feedforward_in_bias]);
        auto& activated = graph.gelu(expanded);
        auto& contracted = graph.linear(activated, weights_[i + feedforward_out], &weights_[i + feedforward_out_bias]);
        hidden = &graph.add(residual, contracted);
    }
    auto& normalized = graph.normalize(*hidden, weights_[i], weights_[i + 1]);
    return graph.linear(normalized, weights_[0], nullptr, !graph.training);
}

std::vector<float> Model::next_logits(std::span<const Token> inputs) {
    check_tokens(inputs);
    Graph graph(false);
    return std::move(forward(graph, inputs).data);
}

double Model::train(std::span<const Token> inputs, std::span<const Token> targets, float rate,
                    std::size_t skip_targets, std::span<const std::uint8_t> supervised) {
    check_tokens(inputs);
    check_tokens(targets);
    if (inputs.size() != targets.size() || !std::isfinite(rate) || rate <= 0)
        throw std::invalid_argument("training requires matching inputs and targets and a positive learning rate");
    if (!supervised.empty() && supervised.size() != targets.size())
        throw std::invalid_argument("training mask must match the target length");
    if (skip_targets >= targets.size())
        throw std::invalid_argument("training requires at least one supervised target");
    const auto count = supervised.empty() ? targets.size() - skip_targets :
        static_cast<std::size_t>(std::count_if(supervised.begin() + skip_targets, supervised.end(),
                                               [](std::uint8_t item) { return item != 0; }));
    if (count == 0) throw std::invalid_argument("training requires at least one supervised target");
    if (steps_ == std::numeric_limits<std::uint64_t>::max())
        throw std::runtime_error("training step counter exhausted");
    if (optimizer_.empty()) {
        if (steps_ != 0) throw std::logic_error("load optimizer state to resume training");
        std::vector<OptimizerState> states;
        states.reserve(weights_.size());
        for (const auto& weight : weights_)
            states.push_back({std::vector<float>(weight.data.size()), std::vector<float>(weight.data.size())});
        optimizer_ = std::move(states);
    }
    for (auto& weight : weights_) weight.enable_grad();

    double total_loss = 0;
    {
        Graph graph(true);
        auto& logits = forward(graph, inputs);
        const float mean_gradient = 1.0f / static_cast<float>(count);
        for (std::size_t t = skip_targets; t < logits.rows; ++t) {
            if (!supervised.empty() && !supervised[t]) continue;
            const float* row = &logits.data[t * logits.cols];
            float* gradient = &logits.grad[t * logits.cols];
            const float maximum = *std::max_element(row, row + logits.cols);
            float sum = 0;
            for (std::size_t i = 0; i < logits.cols; ++i) {
                gradient[i] = std::exp(row[i] - maximum);
                sum += gradient[i];
            }
            total_loss += static_cast<double>(maximum) - row[targets[t]] + std::log(sum);
            for (std::size_t i = 0; i < logits.cols; ++i) gradient[i] *= mean_gradient / sum;
            gradient[targets[t]] -= mean_gradient;
        }
        graph.backward();
    }

    double squared_norm = 0;
    for (const auto& weight : weights_)
        for (const float gradient : weight.grad) squared_norm += static_cast<double>(gradient) * gradient;
    if (!std::isfinite(squared_norm) || !std::isfinite(total_loss))
        throw std::runtime_error("training produced non-finite loss or gradients");
    const float clip = static_cast<float>(1.0 / std::max(1.0, std::sqrt(squared_norm)));
    constexpr float beta1 = 0.9f;
    constexpr float beta2 = 0.95f;
    ++steps_;
    const float correct1 = static_cast<float>(1 - std::pow(static_cast<double>(beta1), steps_));
    const float correct2 = static_cast<float>(1 - std::pow(static_cast<double>(beta2), steps_));
    for (std::size_t index = 0; index < weights_.size(); ++index) {
        auto& weight = weights_[index];
        auto& state = optimizer_[index];
        const float decay = weight.rows > 1 ? 0.1f : 0.0f;
        for (std::size_t i = 0; i < weight.data.size(); ++i) {
            const float gradient = weight.grad[i] * clip;
            state.first[i] = beta1 * state.first[i] + (1 - beta1) * gradient;
            state.second[i] = beta2 * state.second[i] + (1 - beta2) * gradient * gradient;
            weight.data[i] -= rate * (state.first[i] / correct1 /
                (std::sqrt(state.second[i] / correct2) + 1e-8f) + decay * weight.data[i]);
        }
    }
    std::fill(identity_layers_.begin(), identity_layers_.end(), false);
    return total_loss / static_cast<double>(count);
}

void Model::save(const std::filesystem::path& path) const {
    if (steps_ != 0 && optimizer_.empty())
        throw std::logic_error("load optimizer state before saving a training checkpoint");
    auto staging = path;
    staging += ".tmp." + std::to_string(std::random_device{}());
    try {
        std::ofstream file(staging, std::ios::binary | std::ios::trunc);
        write(file, magic.data(), magic.size());
        const std::array fields{config_.vocab, config_.context, config_.layers, config_.width,
                                config_.heads, config_.local_window};
        write(file, fields.data(), sizeof(fields));
        write(file, &steps_, sizeof(steps_));
        for (const auto& weight : weights_)
            write(file, weight.data.data(), weight.data.size() * sizeof(float));
        if (steps_ != 0) {
            for (const auto& state : optimizer_) {
                write(file, state.first.data(), state.first.size() * sizeof(float));
                write(file, state.second.data(), state.second.size() * sizeof(float));
            }
        }
        file.close();
        if (!file) throw std::runtime_error("could not close checkpoint");
        std::filesystem::rename(staging, path);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(staging, ignored);
        throw;
    }
}

Model Model::load(const std::filesystem::path& path, bool for_training) {
    std::ifstream file(path, std::ios::binary);
    auto signature = magic;
    read(file, signature.data(), signature.size());
    if (signature != magic) throw std::runtime_error("unrecognized checkpoint format");
    std::array<std::uint32_t, 6> fields{};
    std::uint64_t steps = 0;
    read(file, fields.data(), sizeof(fields));
    read(file, &steps, sizeof(steps));
    Config config{fields[0], fields[1], fields[2], fields[3], fields[4], fields[5]};
    const auto expected = header_bytes + config.parameters() * sizeof(float) * (steps == 0 ? 1 : 3);
    if (std::filesystem::file_size(path) != expected)
        throw std::runtime_error("checkpoint size does not match its header");
    Model model(config);
    model.initialize(nullptr, config.layers);
    model.steps_ = steps;
    for (auto& weight : model.weights_) read(file, weight.data.data(), weight.data.size() * sizeof(float));
    model.find_identity_layers();
    if (for_training && steps != 0) {
        for (const auto& weight : model.weights_) {
            auto& state = model.optimizer_.emplace_back();
            state.first.resize(weight.data.size());
            state.second.resize(weight.data.size());
            read(file, state.first.data(), state.first.size() * sizeof(float));
            read(file, state.second.data(), state.second.size() * sizeof(float));
        }
    }
    return model;
}

Token sample(std::span<const float> logits, float temperature, std::size_t top_k, std::mt19937& random) {
    if (logits.empty() || temperature < 0 || !std::isfinite(temperature))
        throw std::invalid_argument("sampling requires logits and a nonnegative finite temperature");
    for (const float logit : logits)
        if (!std::isfinite(logit)) throw std::runtime_error("non-finite model logits");
    const auto best = std::max_element(logits.begin(), logits.end());
    if (temperature == 0 || top_k == 1) return static_cast<Token>(best - logits.begin());

    std::vector<Token> order(logits.size());
    std::iota(order.begin(), order.end(), Token{0});
    if (top_k != 0 && top_k < order.size()) {
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](Token a, Token b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
        order.resize(top_k);
    }
    std::vector<double> probabilities;
    probabilities.reserve(order.size());
    for (const auto token : order)
        probabilities.push_back(std::exp((static_cast<double>(logits[token]) - *best) / temperature));
    return order[std::discrete_distribution<std::size_t>(probabilities.begin(), probabilities.end())(random)];
}

} // namespace gpt
