#include "gpt.h"
#include "tokenizer.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace {

using namespace gpt;
using namespace std::string_view_literals;

constexpr std::string_view usage = R"(GPT-3 C++ reference implementation

  gpt3 info [tiny|125m|400m|175b] [--window N]
  gpt3 demo [--steps N]
  gpt3 train CORPUS CHECKPOINT STEPS [--profile tiny|125m|400m|175b] [--window N]
             [--context N] [--width N] [--format text|dialogue] [--seq N] [--lr FLOAT] [--seed N] [--bpe RANKS]
  gpt3 grow SOURCE CHECKPOINT [--profile 400m] [--context N] [--seed N]
  gpt3 tune-tied SOURCE CORPUS CHECKPOINT STEPS [--tied-width N] [--tied-heads N]
                [--layers N] [--lr FLOAT] [--seed N] [--bpe RANKS] [--conversation-pass]
  gpt3 resume CORPUS CHECKPOINT STEPS [--format text|dialogue]
              [--seq N] [--lr FLOAT] [--seed N] [--bpe RANKS]
  gpt3 generate CHECKPOINT PROMPT [--tokens N] [--temp FLOAT] [--top-k N]
                [--context N] [--seed N] [--bpe RANKS] [--tied-width N --tied-heads N]
  gpt3 chat [CHECKPOINT] [--tokens N] [--temp FLOAT] [--top-k N]
            [--context N] [--seed N] [--bpe RANKS] [--math] [--steps] [--tied-width N --tied-heads N]
  gpt3 tokenize TEXT [--bpe RANKS]
)";

template<class T>
T number(std::string_view text, std::string_view name) {
    T value{};
    const auto end = text.data() + text.size();
    const auto [last, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || last != end)
        throw std::invalid_argument("invalid value for " + std::string(name));
    return value;
}

class Arguments {
public:
    Arguments(int argc, char** argv) {
        for (int i = 2; i < argc; ++i) args_.emplace_back(argv[i]);
    }

    std::string_view positional(std::string_view name) {
        if (cursor_ == args_.size())
            throw std::invalid_argument("missing " + std::string(name));
        return args_[cursor_++];
    }

    bool has_positional() const {
        return cursor_ < args_.size() && !args_[cursor_].starts_with("--");
    }

    void options(std::initializer_list<std::string_view> allowed,
                 std::initializer_list<std::string_view> flags = {}) {
        while (cursor_ < args_.size()) {
            const auto key = positional("option");
            const bool flag = std::find(flags.begin(), flags.end(), key) != flags.end();
            if (!flag && std::find(allowed.begin(), allowed.end(), key) == allowed.end())
                throw std::invalid_argument("unexpected argument " + std::string(key));
            if (!options_.emplace(key, flag ? ""sv : positional(key)).second)
                throw std::invalid_argument("duplicate option " + std::string(key));
        }
    }

    bool has(std::string_view key) const { return options_.contains(key); }

    std::string_view get(std::string_view key, std::string_view fallback = {}) const {
        const auto item = options_.find(key);
        return item == options_.end() ? fallback : item->second;
    }

    template<class T>
    T get_number(std::string_view key, T fallback) const {
        return has(key) ? number<T>(get(key), key) : fallback;
    }

private:
    std::vector<std::string_view> args_;
    std::size_t cursor_ = 0;
    std::unordered_map<std::string_view, std::string_view> options_;
};

Config profile(std::string_view name, const Arguments& args) {
    Config config;
    if (name == "125m") config = {50257, 2048, 12, 768, 12, 256};
    else if (name == "400m") config = {769, 96, 32, 1024, 16, 16};
    else if (name == "175b") config = {50257, 2048, 96, 12288, 96, 256};
    else if (name != "tiny") throw std::invalid_argument("unknown model profile " + std::string(name));
    config.context = args.get_number("--context", config.context);
    config.width = args.get_number("--width", config.width);
    config.local_window = args.get_number("--window", config.local_window);
    return config;
}

std::string read_corpus(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("could not open corpus " + path.string());
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

template<class TrainStep>
void train_steps(Model& model, std::size_t steps, std::uint32_t seed, std::size_t report_every,
                 TrainStep train_step) {
    if (steps == 0) throw std::invalid_argument("training requires at least one step");
    double loss = 0;
    std::size_t count = 0;
    for (std::size_t i = 0; i < steps; ++i) {
        const auto step = model.steps();
        std::seed_seq window_seed{seed, static_cast<std::uint32_t>(step),
                                  static_cast<std::uint32_t>(step >> 32)};
        std::mt19937 random(window_seed);
        loss += train_step(random);
        ++count;
        if (i == 0 || count == report_every || i + 1 == steps) {
            std::cerr << "step " << model.steps() << "  loss " << std::fixed << std::setprecision(4)
                      << loss / static_cast<double>(count) << '\n';
            count = 0;
            loss = 0;
        }
    }
}

void train(Model& model, std::span<const Token> data, std::size_t steps,
           std::size_t length, float rate, std::uint32_t seed) {
    if (length == 0 || length > model.config().context || length >= data.size())
        throw std::invalid_argument("sequence length must fit the model context and leave one target token");
    std::uniform_int_distribution<std::size_t> positions(0, data.size() - length - 1);
    train_steps(model, steps, seed, 25, [&](auto& random) {
        const auto start = positions(random);
        return model.train(data.subspan(start, length), data.subspan(start + 1, length), rate);
    });
}

struct GenerationOptions {
    std::size_t tokens;
    float temperature;
    std::size_t top_k;
    std::size_t context;
};

GenerationOptions generation_options(const Arguments& args, const Model& model, bool starter) {
    const GenerationOptions options{
        args.get_number<std::size_t>("--tokens", 64),
        args.get_number("--temp", starter ? 0.0f : 0.8f),
        args.get_number<std::size_t>("--top-k", 40),
        args.get_number<std::size_t>("--context", model.config().context),
    };
    if (!std::isfinite(options.temperature) || options.temperature < 0)
        throw std::invalid_argument("--temp must be nonnegative and finite");
    if (options.context == 0 || options.context > model.config().context)
        throw std::invalid_argument("--context must be between 1 and the model context length");
    return options;
}

constexpr auto user_role = "\nUser:"sv;
constexpr auto assistant_role = "\nAssistant:"sv;

struct DialogueExample {
    std::vector<Token> tokens;
    std::size_t skip_targets = 0;
    std::vector<std::uint8_t> supervised;
};

std::vector<DialogueExample> read_dialogues(std::string_view corpus, const Tokenizer& tokenizer,
                                            std::size_t context, bool whole_conversation = false) {
    std::istringstream input{std::string(corpus)};
    std::vector<DialogueExample> examples;
    std::string transcript;
    DialogueExample conversation;
    const auto append = [&](std::string_view text, bool score) {
        const auto tokens = tokenizer.encode(text);
        conversation.tokens.insert(conversation.tokens.end(), tokens.begin(), tokens.end());
        conversation.supervised.insert(conversation.supervised.end(), tokens.size(), score);
    };
    const auto finish = [&] {
        if (conversation.tokens.empty()) return;
        conversation.tokens.push_back(tokenizer.end_of_text());
        // A row predicts the token after it. Score every reply and the final EOS.
        conversation.supervised.erase(conversation.supervised.begin());
        conversation.supervised.push_back(1);
        examples.push_back(std::move(conversation));
        conversation = {};
    };
    bool needs_reply = false;
    std::size_t line_number = 0;
    for (std::string line; std::getline(input, line);) {
        ++line_number;
        if (line.ends_with('\r')) line.pop_back();
        if (line.empty() && !needs_reply) {
            transcript.clear();
            finish();
        } else if (!needs_reply && line.starts_with("User: ") && line.size() > 6) {
            if (whole_conversation) {
                std::string prompt = '\n' + line;
                prompt += assistant_role;
                append(prompt, false);
            } else {
                transcript += '\n' + line;
            }
            needs_reply = true;
        } else if (needs_reply && line.starts_with("Assistant: ") && line.size() > 11) {
            const auto reply = std::string_view(line).substr(10);
            if (whole_conversation) {
                append(reply, true);
                if (conversation.tokens.size() > context)
                    throw std::invalid_argument("dialogue exceeds the model context at line " + std::to_string(line_number));
                needs_reply = false;
                continue;
            }
            transcript += assistant_role;
            auto tokens = tokenizer.encode(transcript);
            const auto skip_targets = tokens.size() - 1;
            const auto response_tokens = tokenizer.encode(reply);
            tokens.insert(tokens.end(), response_tokens.begin(), response_tokens.end());
            if (tokens.size() > context)
                throw std::invalid_argument("dialogue exceeds the model context at line " + std::to_string(line_number));
            tokens.push_back(tokenizer.end_of_text());
            examples.push_back({std::move(tokens), skip_targets, {}});
            transcript += reply;
            needs_reply = false;
        } else {
            throw std::invalid_argument("expected alternating User and Assistant lines at line " +
                                        std::to_string(line_number));
        }
    }
    if (!needs_reply) finish();
    if (needs_reply || examples.empty())
        throw std::invalid_argument("dialogue corpus must contain complete User and Assistant turns");
    return examples;
}

void train_dialogues(Model& model, const Tokenizer& tokenizer, std::string_view corpus,
                     std::size_t steps, float rate, std::uint32_t seed, bool whole_conversation = false) {
    const auto examples = read_dialogues(corpus, tokenizer, model.config().context, whole_conversation);
    const auto update = [&](const DialogueExample& example) {
        const std::span<const Token> tokens = example.tokens;
        return model.train(tokens.first(tokens.size() - 1), tokens.subspan(1), rate,
                           example.skip_targets, example.supervised);
    };
    if (whole_conversation) {
        std::cerr << "Training on " << examples.size() << " conversations, shuffled once per pass\n";
        std::vector<std::size_t> order(examples.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 shuffle(seed);
        std::size_t cursor = order.size();
        train_steps(model, steps, seed, 250, [&](auto&) {
            if (cursor == order.size()) {
                std::shuffle(order.begin(), order.end(), shuffle);
                cursor = 0;
            }
            return update(examples[order[cursor++]]);
        });
        return;
    }
    std::cerr << "Training on " << examples.size() << " assistant replies\n";
    std::uniform_int_distribution<std::size_t> select(0, examples.size() - 1);
    train_steps(model, steps, seed, 250, [&](auto& random) {
        return update(examples[select(random)]);
    });
}

std::string complete(Model& model, const Tokenizer& tokenizer, std::string_view prompt,
                     const GenerationOptions& options, std::mt19937& random, bool stop_at_role = false) {
    auto history = tokenizer.encode(prompt);
    if (history.empty()) history.push_back(tokenizer.end_of_text());
    if (history.size() > options.context) history.erase(history.begin(), history.end() - options.context);
    std::string completion;
    for (std::size_t i = 0; i < options.tokens; ++i) {
        const auto id = sample(model.next_logits(history), options.temperature, options.top_k, random);
        if (id == tokenizer.end_of_text()) break;
        const auto start = completion.size();
        completion += tokenizer.decode(std::span(&id, 1));
        if (stop_at_role) {
            const auto search_start = start - std::min(start, assistant_role.size() - 1);
            const auto end = std::min(completion.find(user_role, search_start),
                                      completion.find(assistant_role, search_start));
            if (end != std::string::npos) {
                completion.resize(end);
                break;
            }
        }
        if (history.size() == options.context) history.erase(history.begin());
        history.push_back(id);
    }
    return completion;
}

Model starter_chat_model(const Tokenizer& tokenizer) {
    constexpr std::array dialogues{
        "\nUser: Hi\nAssistant: Hello! How are you?\nUser: I'm good\nAssistant: Glad to hear it!"sv,
        "\nUser: Who are you?\nAssistant: I'm a tiny C++ chatbot."sv,
        "\nUser: What's 2+2?\nAssistant: 4."sv,
        "\nUser: Tell me a joke\nAssistant: Why did the byte cross the bus?"sv,
        "\nUser: Thanks\nAssistant: You're welcome!"sv,
        "\nUser: Bye\nAssistant: See you!"sv,
    };
    Config config;
    config.context = 96;
    Model model(config, 42u);
    std::array<std::vector<Token>, dialogues.size()> examples;
    std::array<std::size_t, dialogues.size()> order;
    for (std::size_t i = 0; i < dialogues.size(); ++i) {
        examples[i] = tokenizer.encode(dialogues[i]);
        examples[i].push_back(tokenizer.end_of_text());
        order[i] = i;
    }
    std::mt19937 random(42u);
    for (int epoch = 0; epoch < 180; ++epoch) {
        std::shuffle(order.begin(), order.end(), random);
        for (const auto i : order) {
            const std::span<const Token> data = examples[i];
            model.train(data.first(data.size() - 1), data.subspan(1), 0.002f);
        }
    }
    return model;
}

struct MathRequest {
    char operation;
    std::optional<int> left;
    int right;
};

std::optional<MathRequest> parse_math(const std::string& line, bool extended) {
    constexpr auto ignore_case = std::regex_constants::icase;
    static const std::regex expression(
        R"(\s*(?:(?:what is|calculate|compute|how much is)\s+)?([0-9]{1,2})\s*(\+|-|\*|/|plus|minus|times|divided by)\s*([0-9]{1,2})\s*[?.!]?\s*)",
        ignore_case);
    static const std::regex instruction(
        R"(\s*(add|subtract|multiply|divide)\s+([0-9]{1,2})\s+(?:and|from|by)\s+([0-9]{1,2})\s*[?.!]?\s*)",
        ignore_case);
    static const std::regex follow_up(
        R"(\s*(?:now\s+)?(add|subtract)\s+([0-9]{1,2})(?:\s+(?:to|from)\s+(?:that|it))?\s*[?.!]?\s*)",
        ignore_case);
    static const std::regex scale(
        R"(\s*(?:now\s+)?(multiply|divide)\s+(?:that|it)\s+by\s+([0-9]{1,2})\s*[?.!]?\s*)",
        ignore_case);
    const auto operation = [](const std::string& word) {
        switch (word.front()) {
            case '+': case 'p': case 'P': case 'a': case 'A': return '+';
            case '-': case 's': case 'S': return '-';
            case 'm': case 'M': return word.size() == 5 ? '-' : '*';
            case '*': case 't': case 'T': return '*';
            default: return '/';
        }
    };
    std::smatch parts;
    if (std::regex_match(line, parts, expression))
        return MathRequest{operation(parts[2]), std::stoi(parts[1]), std::stoi(parts[3])};
    if (std::regex_match(line, parts, instruction)) {
        const char op = operation(parts[1]);
        const bool reverse = op == '-';
        return MathRequest{op, std::stoi(parts[reverse ? 3 : 2]), std::stoi(parts[reverse ? 2 : 3])};
    }
    if (std::regex_match(line, parts, follow_up) || (extended && std::regex_match(line, parts, scale)))
        return MathRequest{operation(parts[1]), std::nullopt, std::stoi(parts[2])};
    return std::nullopt;
}

std::string math_prompt(const MathRequest& request) {
    const auto digits = [](int operand) {
        return std::to_string(operand / 10) + ' ' + std::to_string(operand % 10);
    };
    const std::string op(1, request.operation);
    if (request.left) return "Math " + op + ' ' + digits(*request.left) + ' ' + digits(request.right);
    return "Math next " + op + ' ' + digits(request.right);
}

struct WorkedAnswer {
    std::string display;
    std::string transcript;
};

class WorkedArithmetic {
public:
    void reset() { results_.clear(); }

    std::optional<WorkedAnswer> answer(const std::string& line, const std::optional<MathRequest>& request) {
        if (request) return calculate(*request);

        constexpr auto ignore_case = std::regex_constants::icase;
        static const std::regex start(R"(\s*start (?:with|at)\s+([0-9]{1,2})\s*[?.!]?\s*)", ignore_case);
        static const std::regex recall(
            R"(\s*(what was the starting result|what was the original answer|what was the result before the last step|what is the result now|undo the last step)\s*[?.!]?\s*)",
            ignore_case);
        std::smatch parts;
        if (std::regex_match(line, parts, start)) {
            results_ = {{std::stoi(parts[1]), 1}};
            return reply("Start at " + results_.back().text() + '.', results_.back());
        }
        if (!std::regex_match(line, parts, recall)) return std::nullopt;
        if (results_.empty()) return note("Start with an arithmetic problem first.");

        std::string question = parts[1];
        std::transform(question.begin(), question.end(), question.begin(),
                       [](unsigned char byte) { return static_cast<char>(std::tolower(byte)); });
        if (question == "what is the result now")
            return reply("The current result is " + results_.back().text() + '.', results_.back());
        if (question == "what was the starting result" || question == "what was the original answer")
            return reply("The starting result was " + results_.front().text() + '.', results_.front());
        if (results_.size() < 2) return note("There is no earlier step in this calculation.");
        if (question == "undo the last step") {
            const auto removed = results_.back().text();
            results_.pop_back();
            return reply("Undo " + removed + " and return to " + results_.back().text() + '.', results_.back());
        }
        const auto& previous = results_[results_.size() - 2];
        return reply("Before the last step, the result was " + previous.text() + '.', previous);
    }

private:
    // One- or two-digit operands can be applied without overflowing intermediates at this bound.
    static constexpr std::int64_t limit = 1'000'000'000'000;

    struct Value {
        std::int64_t numerator;
        std::int64_t denominator;

        std::string text() const {
            auto result = std::to_string(numerator);
            if (denominator != 1) result += '/' + std::to_string(denominator);
            return result;
        }
    };

    static WorkedAnswer note(const std::string& message) { return {message, " " + message}; }
    static WorkedAnswer reply(std::string message, const Value& result) {
        return {std::move(message), " " + result.text() + '.'};
    }

    WorkedAnswer calculate(const MathRequest& request) {
        if (!request.left && results_.empty()) return note("Start with an arithmetic problem first.");
        const Value left = request.left ? Value{*request.left, 1} : results_.back();
        const auto right = request.right;
        auto result = left;
        switch (request.operation) {
            case '+': result.numerator += right * left.denominator; break;
            case '-': result.numerator -= right * left.denominator; break;
            case '*': result.numerator *= right; break;
            case '/':
                if (right == 0) return note("Division by zero is undefined.");
                result.denominator *= right;
                break;
        }
        const auto divisor = std::gcd(result.numerator, result.denominator);
        result.numerator /= divisor;
        result.denominator /= divisor;
        if (result.numerator > limit || result.numerator < -limit || result.denominator > limit)
            return note("The exact result exceeds the supported range.");

        const std::string op = " " + std::string(1, request.operation) + ' ';
        auto display = left.text() + op + std::to_string(right);
        const auto tens = right / 10 * 10;
        const auto ones = right % 10;
        if (left.denominator != 1 && (request.operation == '+' || request.operation == '-')) {
            display += " = (" + std::to_string(left.numerator) + op +
                       std::to_string(right * left.denominator) + ") / " + std::to_string(left.denominator);
        } else if (left.denominator == 1 && tens != 0 && ones != 0) {
            if (request.operation == '+' || request.operation == '-') {
                const auto intermediate = left.numerator + (request.operation == '+' ? tens : -tens);
                display += " = " + std::to_string(intermediate) + op + std::to_string(ones);
            } else if (request.operation == '*') {
                display += " = " + std::to_string(left.numerator * tens) + " + " +
                           std::to_string(left.numerator * ones);
            }
        }
        if (request.left) results_.clear();
        results_.push_back(result);
        return reply(display + " = " + result.text() + '.', result);
    }

    std::vector<Value> results_;
};

void chat(Model& model, const Tokenizer& tokenizer, const GenerationOptions& options, std::uint32_t seed,
          bool normalize_math, bool show_steps) {
    WorkedArithmetic arithmetic;
    std::mt19937 random(seed);
    std::string transcript;
    std::cout << "/reset clears the conversation. /exit quits.\n";
    for (std::string line;;) {
        std::cout << "You> " << std::flush;
        if (!std::getline(std::cin, line)) {
            std::cout << '\n';
            break;
        }
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos) continue;
        const auto command = std::string_view(line).substr(first, line.find_last_not_of(" \t\r") - first + 1);
        if (command == "/exit") break;
        if (command == "/reset") {
            transcript.clear();
            arithmetic.reset();
            std::cout << "Conversation cleared.\n";
            continue;
        }

        const auto request = normalize_math || show_steps ? parse_math(line, show_steps) : std::nullopt;
        const auto worked = show_steps ? arithmetic.answer(line, request) : std::nullopt;
        transcript += user_role;
        transcript += ' ';
        transcript += normalize_math && request ? math_prompt(*request) : line;
        transcript += assistant_role;
        const auto answer = worked ? worked->display : complete(model, tokenizer, transcript, options, random, true);
        transcript += worked ? worked->transcript : answer;
        const auto ids = tokenizer.encode(transcript);
        if (ids.size() > options.context)
            transcript = tokenizer.decode(std::span(ids).last(options.context));

        const auto start = answer.find_first_not_of(" \t\r\n");
        std::cout << "Assistant> ";
        if (start == std::string::npos) {
            std::cout << "(no reply)";
        } else {
            for (const unsigned char byte : std::string_view(answer).substr(start)) {
                if (byte == '\n' || byte == '\t' || (byte >= 0x20 && byte != 0x7F))
                    std::cout.put(static_cast<char>(byte));
            }
        }
        std::cout << '\n';
    }
}

void train_command(Arguments& args, bool resume) {
    const std::filesystem::path corpus(args.positional("corpus path"));
    const std::filesystem::path checkpoint(args.positional("checkpoint path"));
    const auto steps = number<std::size_t>(args.positional("steps"), "steps");
    if (resume) args.options({"--format", "--seq", "--lr", "--seed", "--bpe"});
    else args.options({"--profile", "--window", "--context", "--width", "--format", "--seq", "--lr", "--seed", "--bpe"});
    if (!resume && std::filesystem::exists(checkpoint))
        throw std::invalid_argument("checkpoint exists; use resume or choose a new output path");
    const Tokenizer tokenizer(std::filesystem::path(args.get("--bpe")));
    auto config = profile(args.get("--profile", "tiny"), args);
    if (!resume && config.vocab == Tokenizer::bpe_vocab && tokenizer.vocab() != config.vocab)
        throw std::invalid_argument("this profile requires --bpe RANKS");
    config.vocab = tokenizer.vocab();
    config.validate();
    const auto seed = args.get_number("--seed", 42u);
    const float rate = args.get_number("--lr", 0.001f);
    if (!std::isfinite(rate) || rate <= 0) throw std::invalid_argument("--lr must be positive and finite");
    const auto format = args.get("--format", "text");
    if (format != "text" && format != "dialogue")
        throw std::invalid_argument("--format must be text or dialogue");
    if (format == "dialogue" && args.has("--seq"))
        throw std::invalid_argument("dialogue training uses full turns; set --context when creating the checkpoint");
    const auto source = read_corpus(corpus);
    auto model = resume ? Model::load(checkpoint, true) : Model(config, seed);
    if (tokenizer.vocab() != model.config().vocab)
        throw std::invalid_argument("use the same tokenizer as the checkpoint (see --bpe)");
    if (format == "dialogue") {
        train_dialogues(model, tokenizer, source, steps, rate, seed);
    } else {
        auto data = tokenizer.encode(source);
        if (data.empty()) throw std::invalid_argument("corpus must contain at least one token");
        data.push_back(tokenizer.end_of_text());
        const auto length = args.get_number<std::size_t>("--seq", std::min<std::size_t>(32, data.size() - 1));
        train(model, data, steps, length, rate, seed);
    }
    model.save(checkpoint);
    std::cerr << "Saved " << checkpoint.string() << '\n';
}

void tune_tied_command(Arguments& args) {
    const std::filesystem::path source(args.positional("source checkpoint"));
    const std::filesystem::path corpus(args.positional("dialogue corpus path"));
    const std::filesystem::path checkpoint(args.positional("output checkpoint"));
    const auto steps = number<std::size_t>(args.positional("steps"), "steps");
    args.options({"--tied-width", "--tied-heads", "--layers", "--lr", "--seed", "--bpe"},
                 {"--conversation-pass"});
    if (std::filesystem::exists(checkpoint))
        throw std::invalid_argument("output checkpoint exists; choose a new path");
    const Tokenizer tokenizer(std::filesystem::path(args.get("--bpe")));
    const float rate = args.get_number("--lr", 0.00065f);
    if (!std::isfinite(rate) || rate <= 0) throw std::invalid_argument("--lr must be positive and finite");
    auto model = Model::load(source);
    if (tokenizer.vocab() != model.config().vocab)
        throw std::invalid_argument("use the same tokenizer as the checkpoint (see --bpe)");
    auto tied = model.fold_tied(args.get_number("--tied-width", 128u), args.get_number("--tied-heads", 8u),
                                args.get_number("--layers", 4u));
    std::cerr << "Training " << tied.config().parameters() << " tied values across "
              << tied.config().layers << " blocks of the " << model.config().parameters() << "-parameter model\n";
    train_dialogues(tied, tokenizer, read_corpus(corpus), steps, rate, args.get_number("--seed", 42u),
                    args.has("--conversation-pass"));
    model.update_tied(tied);
    model.save(checkpoint);
    std::cerr << "Saved " << checkpoint.string() << " after " << tied.steps() << " tied updates\n";
}

void run(std::string_view command, Arguments& args) {
    if (command == "info") {
        const auto name = args.has_positional() ? args.positional("profile") : "tiny"sv;
        args.options({"--window"});
        const auto config = profile(name, args);
        std::cout << name << ": " << config.parameters() << " trainable parameters\n"
                  << config.layers << " layers, " << config.width << " channels, "
                  << config.heads << " heads of " << config.width / config.heads << " channels\n"
                  << config.context << " context tokens, " << config.local_window << " local attention window, "
                  << config.vocab << " vocabulary entries\n"
                  << std::fixed << std::setprecision(2) << config.parameters() * 4.0 / (1ULL << 30)
                  << " GiB for FP32 weights\n";
    } else if (command == "demo") {
        args.options({"--steps"});
        const Tokenizer tokenizer;
        Model model(Config{}, 42u);
        std::string corpus;
        for (int i = 0; i < 64; ++i) corpus += "The moon is bright. The stars are quiet.\n";
        auto data = tokenizer.encode(corpus);
        train(model, data, args.get_number<std::size_t>("--steps", 300), model.config().context, 0.002f, 42u);
        constexpr auto prompt = "The moon"sv;
        std::mt19937 random(42u);
        std::cout << prompt << complete(model, tokenizer, prompt, {51, 0, 1, model.config().context}, random)
                  << '\n';
    } else if (command == "grow") {
        const std::filesystem::path source(args.positional("source checkpoint"));
        const std::filesystem::path output(args.positional("output checkpoint"));
        args.options({"--profile", "--context", "--seed"});
        if (std::filesystem::exists(output))
            throw std::invalid_argument("output checkpoint exists; choose a new path");
        const auto model = Model::load(source);
        auto target = profile(args.get("--profile", "400m"), args);
        target.vocab = model.config().vocab;
        target.context = args.get_number("--context", model.config().context);
        target.local_window = model.config().local_window;
        auto expanded = model.grow(target, args.get_number("--seed", 42u));
        expanded.save(output);
        std::cout << "Saved " << output.string() << " with " << expanded.config().parameters()
                  << " trainable parameters\n";
    } else if (command == "tune-tied") {
        tune_tied_command(args);
    } else if (command == "train" || command == "resume") {
        train_command(args, command == "resume");
    } else if (command == "generate" || command == "chat") {
        const bool interactive = command == "chat";
        const bool starter = interactive && !args.has_positional();
        const std::filesystem::path checkpoint(starter ? ""sv : args.positional("checkpoint path"));
        const auto prompt = interactive ? ""sv : args.positional("prompt");
        args.options({"--tokens", "--temp", "--top-k", "--context", "--seed", "--bpe", "--tied-width", "--tied-heads"},
                     interactive ? std::initializer_list<std::string_view>{"--math", "--steps"}
                                 : std::initializer_list<std::string_view>{});
        if (starter && args.has("--bpe")) throw std::invalid_argument("--bpe requires a chat checkpoint");
        const bool fold = args.has("--tied-width") || args.has("--tied-heads");
        if (fold && (starter || !args.has("--tied-width") || !args.has("--tied-heads")))
            throw std::invalid_argument("tied inference requires a checkpoint and both --tied-width and --tied-heads");
        const Tokenizer tokenizer(std::filesystem::path(args.get("--bpe")));
        if (starter) std::cout << "Training the tiny demo on a short sample dialogue...\n" << std::flush;
        auto model = starter ? starter_chat_model(tokenizer) : Model::load(checkpoint);
        if (fold) model = model.fold_tied(args.get_number("--tied-width", 0u), args.get_number("--tied-heads", 0u));
        if (tokenizer.vocab() != model.config().vocab)
            throw std::invalid_argument("use the same tokenizer as the checkpoint (see --bpe)");
        const auto options = generation_options(args, model, starter);
        const auto seed = args.get_number("--seed", 42u);
        if (interactive) {
            chat(model, tokenizer, options, seed, args.has("--math"), args.has("--steps"));
        } else {
            std::mt19937 random(seed);
            std::cout << prompt << complete(model, tokenizer, prompt, options, random) << '\n';
        }
    } else if (command == "tokenize") {
        const auto text = args.positional("text");
        args.options({"--bpe"});
        const Tokenizer tokenizer(std::filesystem::path(args.get("--bpe")));
        const auto ids = tokenizer.encode(text);
        for (std::size_t i = 0; i < ids.size(); ++i) std::cout << (i == 0 ? "" : " ") << ids[i];
        std::cout << '\n';
    } else {
        throw std::invalid_argument("unknown command " + std::string(command));
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argv[1] == "--help"sv || argv[1] == "help"sv) {
        std::cout << usage;
        return 0;
    }
    try {
        Arguments args(argc, argv);
        run(argv[1], args);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
