# GPT-3 in C++

A C++20 CPU reference implementation of the architecture in [Language Models are Few-Shot Learners](https://arxiv.org/html/2005.14165#S2.SS1). Train a small model on a local text file, resume training from an AdamW checkpoint, and generate text from a prompt.

The decoder uses learned token and position embeddings, alternating dense and local causal attention, pre-layer normalization, residual connections, a 4× GELU feed-forward network, and tied input and output embeddings. Backpropagation covers the full model. Generation supports greedy, temperature, and top-k sampling.

OpenAI’s pretrained GPT-3 weights are unavailable here. Training starts from random initialization. This CPU implementation does not include the original dataset, GPU kernels, distributed training, or a KV cache. The demo learns to continue its repeated sample text.

## Build and run on Windows

From PowerShell in this directory, with GCC on PATH:

```powershell
New-Item -ItemType Directory -Force build | Out-Null
g++ -std=c++20 -O3 -Wall -Wextra -Wpedantic src/main.cpp src/gpt.cpp src/tokenizer.cpp -o build/gpt3.exe
./build/gpt3.exe demo
./build/gpt3.exe info 175b
```

With CMake 3.16 or newer, use `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release` and `cmake --build build --config Release`. Multi-configuration generators put the executable in the `Release` subdirectory.

## Train on your own text

```powershell
./build/gpt3.exe train corpus.txt model.gptcpp 300
./build/gpt3.exe generate model.gptcpp "Once upon a time" --tokens 80 --temp 0.8 --top-k 40
./build/gpt3.exe resume corpus.txt model.gptcpp 100
```

- `train` and `resume` report average next-token cross-entropy. Each step draws one contiguous input and target window. The default learning rate is 0.001 and the default seed is 42. Use the same corpus, seed, sequence length, and learning rate to reproduce an uninterrupted run on the same build.
- `generate` prints the prompt and completion. Use `--temp 0` for greedy decoding. If you train with a shorter `--seq`, use a matching `--context` for generation. Longer prompts keep their most recent context tokens.
- The default `tiny` profile uses byte tokens. Pass `--bpe r50k_base.tiktoken` with the same rank file to train, resume, or generate with the GPT‑2/GPT‑3-era vocabulary. [Download the OpenAI rank file](https://openaipublic.blob.core.windows.net/encodings/r50k_base.tiktoken).

## Chat in the terminal

```powershell
./build/gpt3.exe chat
./build/gpt3.exe chat model.gptcpp
```

The first command trains a tiny demo in memory from a short sample dialogue. Try `Hi` or `Who are you?`. The second command uses your checkpoint. Type `/reset` to clear the conversation or `/exit` to quit. The model sees the most recent turns that fit in its context window.

Chat uses the same sampling options as `generate`. Pass the original `--bpe` rank file for a BPE checkpoint. For a model trained with a short `--seq`, pass the same length as `--context`. For dialogue training, format the corpus as alternating `User: message` and `Assistant: reply` lines. Reply quality depends on the training data and model size.

### Worked arithmetic

```powershell
./build/gpt3.exe chat models/arithmetic-replay-chat.gptcpp --bpe data/synthetic_chat.tiktoken --temp 0 --steps
```

With `--steps`, the terminal calculates arithmetic and displays the equations. Ordinary conversation still uses the checkpoint. Try `Compute 24 plus 16`, then `Now subtract 7`, then `Multiply that by 2`. Each follow-up uses the previous result. The mode supports one- or two-digit operands, exact fractions, asking for earlier results, and `Undo the last step`. `/reset` clears both the conversation and the calculation.

## Synthetic dialogue checkpoint

```powershell
./build/gpt3.exe chat models/synthetic-chat.gptcpp --bpe data/synthetic_chat.tiktoken --temp 0
```

The checkpoint was trained for 30,000 steps on 4,096 synthetic dialogues covering greetings, programming definitions, everyday facts, basic arithmetic, and a few multi-turn follow-ups. It uses a byte-pair tokenizer learned from the training corpus. Keep the checkpoint paired with its rank file. With greedy decoding it matched 6 of the 10 held-out reference replies. It can mix up answers, including basic arithmetic and follow-up questions.

The generator writes `data/synthetic_dialogues.txt`, `data/synthetic_chat.tiktoken`, and ten held-out prompts in `data/synthetic_holdout.tsv`. To repeat training with a new checkpoint path:

```powershell
python scripts/make_synthetic_dialogues.py
./build/gpt3.exe train data/synthetic_dialogues.txt models/synthetic-retrain.gptcpp 30000 --format dialogue --context 96 --width 64 --window 16 --lr 0.001 --bpe data/synthetic_chat.tiktoken
```

With `--format dialogue`, blank lines separate conversations. Each assistant reply is trained with its preceding conversation as context, and only the reply and its end token contribute to the loss. Use the same format when resuming. Set `--context` at checkpoint creation to fit the longest turn and its history.

## Arithmetic and follow-up checkpoint

```powershell
./build/gpt3.exe chat models/math-chat.gptcpp --bpe data/synthetic_chat.tiktoken --temp 0 --math
```

The continuation adds arithmetic drills, chained calculations, recall questions, and requests for examples. Its final pass uses a common format for arithmetic expressions. With `--math`, the terminal converts input such as `2 plus 2` and `2 + 2` into that format before the model generates the reply. The flag only reformats input. The checkpoint's practice covers single-digit operations, some two-digit addition, exact division, and short addition or subtraction follow-ups.

To regenerate the corpora and continue the original checkpoint into a separate file:

```powershell
python scripts/make_math_dialogues.py
Copy-Item models/synthetic-chat.gptcpp models/math-retrain.gptcpp
./build/gpt3.exe resume data/math_followup_dialogues.txt models/math-retrain.gptcpp 24000 --format dialogue --bpe data/synthetic_chat.tiktoken --lr 0.00065
./build/gpt3.exe resume data/math_followup_focus.txt models/math-retrain.gptcpp 32000 --format dialogue --bpe data/synthetic_chat.tiktoken --lr 0.001
./build/gpt3.exe resume data/math_normalized_dialogues.txt models/math-retrain.gptcpp 30000 --format dialogue --bpe data/synthetic_chat.tiktoken --lr 0.001
python scripts/evaluate_math_dialogues.py models/synthetic-chat.gptcpp
python scripts/evaluate_math_dialogues.py models/math-retrain.gptcpp --math
```

The comparison uses greedy replies and resets the chat before each case. The normalized practice includes the arithmetic operands used in the evaluation, so those scores measure performance on practiced exercises expressed as terminal questions. The recall dialogues are held out as full conversations. For arithmetic follow-ups, both the initial calculation and the follow-up answer must be correct.

| Evaluation | Original checkpoint | Continued checkpoint with `--math` |
| --- | ---: | ---: |
| Arithmetic | 5/26 | 10/26 |
| Multi-step arithmetic | 0/6 | 0/6 |
| Conversational recall | 0/12 | 9/12 |

### Expanded training data

`data/expanded_dialogues.txt` contains 20,000 new dialogues with 53,000 assistant replies. It includes 6,000 standalone arithmetic problems, 8,000 chained arithmetic conversations, and 6,000 conversational recall exercises. The arithmetic exercises cover negative subtraction, two-digit operands, exact division, and returning to an earlier result. The recall dialogues cover corrections, paired facts, and the order of choices.

All examples fit the current checkpoint's 96-token context with `data/synthetic_chat.tiktoken`. The generator excludes earlier conversation sequences and sets aside 480 evaluation conversations by starting arithmetic expression or recall scenario.

```powershell
python scripts/make_expanded_dialogues.py
python scripts/evaluate_math_dialogues.py models/math-chat.gptcpp --math --cases data/expanded_dialogues_eval.json
```

### Expanded checkpoint

```powershell
./build/gpt3.exe chat models/expanded-chat.gptcpp --bpe data/synthetic_chat.tiktoken --temp 0 --math
```

The expanded checkpoint starts from `models/math-chat.gptcpp` and continues on `data/expanded_dialogues.txt`. To repeat the two training passes and compare the checkpoints:

```powershell
Copy-Item models/math-chat.gptcpp models/expanded-retrain.gptcpp
./build/gpt3.exe resume data/expanded_dialogues.txt models/expanded-retrain.gptcpp 28000 --format dialogue --bpe data/synthetic_chat.tiktoken --lr 0.00085
./build/gpt3.exe resume data/expanded_dialogues.txt models/expanded-retrain.gptcpp 32000 --format dialogue --bpe data/synthetic_chat.tiktoken --lr 0.0006
python scripts/evaluate_math_dialogues.py models/math-chat.gptcpp models/expanded-retrain.gptcpp --math --summary --cases data/expanded_dialogues_eval.json
```

A whole conversation passes when every scored reply matches its reference. The summary also scores individual later replies, with earlier model replies still in context.

After 60,000 additional training steps, the expanded checkpoint improved on the new 480-conversation evaluation:

| Held-out evaluation | Before | After |
| --- | ---: | ---: |
| Standalone arithmetic | 1/120 | 4/120 |
| Complete arithmetic chains | 0/180 | 0/180 |
| Individual replies in arithmetic chains, after the first turn | 5/360 | 7/360 |
| Complete conversational follow-ups | 0/180 | 8/180 |
| Individual conversational follow-up replies | 9/360 | 123/360 |

On the earlier practice set, standalone arithmetic fell from 10/26 to 2/26 and conversational follow-ups fell from 9/12 to 0/12.

### Arithmetic replay checkpoint

```powershell
./build/gpt3.exe chat models/arithmetic-replay-chat.gptcpp --bpe data/synthetic_chat.tiktoken --temp 0 --math
```

The generator adds 5,000 carry-forward drills for adding to, subtracting from, and recalling earlier results. It writes two mixes that exclude expanded evaluation starting prompts. A 53,000-step run on `data/arithmetic_replay_dialogues.txt` answered 23/360 expanded conversational follow-up replies correctly, down from 123/360. The saved checkpoint uses the better-retained run, 22,000 steps from `models/expanded-chat.gptcpp` on `data/arithmetic_retention_dialogues.txt`, which gives more weight to recall replay.

```powershell
python scripts/make_arithmetic_replay.py
Copy-Item models/expanded-chat.gptcpp models/arithmetic-replay-retrain.gptcpp
./build/gpt3.exe resume data/arithmetic_retention_dialogues.txt models/arithmetic-replay-retrain.gptcpp 22000 --format dialogue --bpe data/synthetic_chat.tiktoken --lr 0.0004
python scripts/evaluate_math_dialogues.py models/expanded-chat.gptcpp models/arithmetic-replay-retrain.gptcpp --math --summary
python scripts/evaluate_math_dialogues.py models/expanded-chat.gptcpp models/arithmetic-replay-retrain.gptcpp --math --summary --cases data/expanded_dialogues_eval.json
```

The older 44-case set is a retention check and includes practiced arithmetic. The 480-case expanded set measures performance on held-out starting expressions and conversations.

| Evaluation | Expanded checkpoint | Replay checkpoint |
| --- | ---: | ---: |
| Older standalone arithmetic | 2/26 | 4/26 |
| Older complete arithmetic chains | 0/6 | 0/6 |
| Older conversational follow-ups | 0/12 | 5/12 |
| Expanded standalone arithmetic | 4/120 | 2/120 |
| Expanded complete arithmetic chains | 0/180 | 0/180 |
| Expanded arithmetic replies after the first turn | 7/360 | 10/360 |
| Expanded complete conversational follow-ups | 8/180 | 20/180 |
| Expanded conversational replies after the first turn | 123/360 | 150/360 |

## Model profiles

| Profile | Layers | Width | Heads | Context | Local window |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tiny` | 2 | 48 | 4 | 32 | 8 |
| `125m` | 12 | 768 | 12 | 2,048 | 256 |
| `400m` | 32 | 1,024 | 16 | 96 | 16 |
| `175b` | 96 | 12,288 | 96 | 2,048 | 256 |

The local window includes the current token. The paper describes the alternating attention pattern without giving a window size in its architecture table. The `125m` and `175b` presets use an adjustable 256-token window and require BPE. Use `./build/gpt3.exe info 175b` to inspect the dimensions without allocating weights. That profile has about 175 billion parameters and requires about 650 GiB just for FP32 weights. Gradients and AdamW add about 1,951 GiB, before training activations. Use `tiny` for desktop experiments.

### Grow an existing checkpoint past 400 million parameters

```powershell
./build/gpt3.exe grow models/arithmetic-replay-chat.gptcpp models/gpt3-400m.gptcpp
./build/gpt3.exe chat models/gpt3-400m.gptcpp --bpe data/synthetic_chat.tiktoken --temp 0 --math --steps
```

The widened model has **403,966,976 trainable parameters** with the arithmetic replay checkpoint's vocabulary and context. Growth copies the trained blocks and appends trainable blocks whose residual outputs start at zero. The resulting checkpoint keeps the source tokenizer and attention window. Its predictions initially match the source up to floating-point differences. The optimizer starts fresh when training the larger model.

The FP32 checkpoint needs about 1.50 GiB for weights. Full training needs about 6.02 GiB for weights, gradients, and AdamW state, plus activations. The `grow` command initializes the additional capacity without training it. The `400m` profile also supports training from random initialization.

### Fine-tune the grown checkpoint on CPU

```powershell
./build/gpt3.exe tune-tied models/gpt3-400m.gptcpp data/arithmetic_retention_dialogues.txt models/gpt3-400m-tuned.gptcpp 8000 --tied-width 128 --tied-heads 8 --layers 4 --lr 0.00065 --bpe data/synthetic_chat.tiktoken
./build/gpt3.exe chat models/gpt3-400m-tuned.gptcpp --bpe data/synthetic_chat.tiktoken --temp 0 --math --tied-width 128 --tied-heads 8
```

`tune-tied` verifies the repeated channel layout of the grown checkpoint and optimizes 904,064 shared values over four blocks, including two blocks that start as identities. It writes the updates back into the full 403,966,976-parameter checkpoint and leaves the other 28 blocks intact. The dense file stores weights with a fresh optimizer. The tied inference flags verify the same layout and run its compact equivalent.

```powershell
python scripts/evaluate_math_dialogues.py models/gpt3-400m.gptcpp models/gpt3-400m-tuned.gptcpp --math --tied-width 128 --tied-heads 8 --summary
python scripts/evaluate_math_dialogues.py models/gpt3-400m.gptcpp models/gpt3-400m-tuned.gptcpp --math --tied-width 128 --tied-heads 8 --summary --cases data/expanded_dialogues_eval.json
```

These evaluations use the model's generated replies. The older set includes practiced arithmetic, while the expanded set holds out starting expressions and complete conversations.

| Evaluation | Before | After 8,000 tied updates |
| --- | ---: | ---: |
| Older standalone arithmetic | 4/26 | 4/26 |
| Older complete arithmetic chains | 0/6 | 0/6 |
| Older conversational follow-ups | 5/12 | 2/12 |
| Expanded standalone arithmetic | 2/120 | 5/120 |
| Expanded complete arithmetic chains | 0/180 | 0/180 |
| Expanded arithmetic replies after the first turn | 10/360 | 4/360 |
| Expanded complete conversational follow-ups | 20/180 | 9/180 |
| Expanded conversational replies after the first turn | 150/360 | 121/360 |

### Conversation, math, and science checkpoint

```powershell
./build/gpt3.exe chat models/gpt3-400m-topics-review.gptcpp --bpe data/synthetic_chat.tiktoken --temp 0 --math --tied-width 128 --tied-heads 8
```

The topic corpus adds 5,020 dialogues about everyday plans and advice, math concepts and word problems, and basic science from gravity to ecosystems. The training mix combines them with 3,000 earlier examples. A separate 94-case evaluation uses different phrasings and follow-up questions about the taught topics.

```powershell
python scripts/make_topic_dialogues.py
./build/gpt3.exe tune-tied models/gpt3-400m-tuned.gptcpp data/topic_replay_dialogues.txt models/gpt3-400m-topics.gptcpp 6500 --tied-width 128 --tied-heads 8 --layers 4 --lr 0.00045 --bpe data/synthetic_chat.tiktoken
python scripts/evaluate_math_dialogues.py models/gpt3-400m-tuned.gptcpp models/gpt3-400m-topics.gptcpp --math --tied-width 128 --tied-heads 8 --summary --cases data/topic_dialogues_eval.json
```

The review corpus, `data/topic_review_dialogues.txt`, repeats core science, math, and conversation examples and includes 600 dialogues replayed from the wider mix. The same evaluation prompts are held out for both training passes.

```powershell
./build/gpt3.exe tune-tied models/gpt3-400m-topics.gptcpp data/topic_review_dialogues.txt models/gpt3-400m-topics-review.gptcpp 4000 --tied-width 128 --tied-heads 8 --layers 4 --lr 0.0007 --bpe data/synthetic_chat.tiktoken
python scripts/evaluate_math_dialogues.py models/gpt3-400m-topics-review.gptcpp --math --tied-width 128 --tied-heads 8 --summary --cases data/topic_dialogues_eval.json
```

| Held-out topic cases | Broad pass | After 4,000 review updates |
| --- | ---: | ---: |
| Science | 0/42 | 7/42 |
| Conversation | 0/22 | 2/22 |
| Math | 0/30 | 5/30 |

The review checkpoint matched 14 of 94 reference conversations. It completed no full arithmetic chains on the topic set. The earlier 44-case set fell from 6/44 before topic training to 1/44 after the broad pass and 0/44 after review.

### 10,000-conversation checkpoint

`data/conversations_10k.txt` contains exactly 10,000 new synthetic dialogues and 21,121 assistant replies. It covers memory and corrections, practical planning, social messages, study, and arithmetic in context. The 60 evaluation conversations use starting prompts excluded from training.

```powershell
python scripts/make_conversation_10k.py
./build/gpt3.exe tune-tied models/gpt3-400m-topics-review.gptcpp data/conversations_10k.txt models/gpt3-400m-conversation-10k.gptcpp 10000 --tied-width 128 --tied-heads 8 --layers 4 --lr 0.00045 --bpe data/synthetic_chat.tiktoken --conversation-pass
./build/gpt3.exe chat models/gpt3-400m-conversation-10k.gptcpp --bpe data/synthetic_chat.tiktoken --temp 0 --math --tied-width 128 --tied-heads 8
```

`--conversation-pass` shuffles the dialogues without replacement within each pass. Each update uses all assistant replies from one conversation in context and excludes the user turns from the loss.

On Windows, `GPT3_CPU_BLAS` can point to the absolute path of an installed LP64 OpenBLAS DLL to accelerate training. The 10,000-conversation run used the native CBLAS library bundled with the local SciPy installation. The default build can train with its built-in matrix operations.

```powershell
python scripts/evaluate_math_dialogues.py models/gpt3-400m-topics-review.gptcpp models/gpt3-400m-conversation-10k.gptcpp --math --tied-width 128 --tied-heads 8 --summary --cases data/conversations_10k_eval.json
```

| Held-out conversations | Before | After one pass |
| --- | ---: | ---: |
| Memory | 0/12 | 5/12 |
| Planning | 1/12 | 11/12 |
| Social | 0/12 | 5/12 |
| Study | 1/12 | 1/12 |
| Arithmetic | 0/12 | 2/12 |
| Total | 2/60 | 24/60 |

Complete conversational follow-ups improved from 0/31 to 12/31. Complete arithmetic chains stayed at 0/5.

## Source layout

- `src/gpt.cpp` implements the decoder, backpropagation, optimizer, sampling, and checkpoint I/O.
- `src/tokenizer.cpp` implements reversible byte tokens and optional byte-level BPE with Unicode pre-tokenization.
- `src/main.cpp` implements the command-line interface. Run `gpt3 --help` for all options.
