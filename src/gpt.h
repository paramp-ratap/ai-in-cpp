#pragma once

#include <cstdint>
#include <filesystem>
#include <random>
#include <span>
#include <vector>

namespace gpt {

using Token = std::uint32_t;

struct Config {
    std::uint32_t vocab = 257;
    std::uint32_t context = 32;
    std::uint32_t layers = 2;
    std::uint32_t width = 48;
    std::uint32_t heads = 4;
    std::uint32_t local_window = 8;

    void validate() const;
    std::uint64_t parameters() const;
};

class Model {
public:
    explicit Model(Config config, std::uint32_t seed);

    const Config& config() const { return config_; }
    std::uint64_t steps() const { return steps_; }

    // Targets are shifted by one position. A zero mask entry excludes a target from the loss.
    double train(std::span<const Token> inputs, std::span<const Token> targets, float rate,
                 std::size_t skip_targets = 0, std::span<const std::uint8_t> supervised = {});
    std::vector<float> next_logits(std::span<const Token> inputs);
    Model grow(Config target, std::uint32_t seed) const;
    Model fold_tied(std::uint32_t width, std::uint32_t heads, std::uint32_t layers = 0) const;
    void update_tied(const Model& compact);
    void save(const std::filesystem::path& path) const;
    static Model load(const std::filesystem::path& path, bool for_training = false);

private:
    struct Tensor {
        std::size_t rows;
        std::size_t cols;
        std::vector<float> data;
        std::vector<float> grad;

        Tensor(std::size_t rows, std::size_t cols, float value = 0);
        void enable_grad();
    };

    struct Graph;
    struct OptimizerState {
        std::vector<float> first;
        std::vector<float> second;
    };

    explicit Model(Config config);
    void initialize(std::mt19937* random, std::size_t active_layers);
    void find_identity_layers();
    Tensor& forward(Graph& graph, std::span<const Token> inputs);
    void check_tokens(std::span<const Token> inputs) const;

    Config config_;
    std::vector<Tensor> weights_;
    std::vector<bool> identity_layers_;
    std::vector<OptimizerState> optimizer_;
    std::uint64_t steps_ = 0;
};

Token sample(std::span<const float> logits, float temperature, std::size_t top_k,
             std::mt19937& random);

} // namespace gpt
