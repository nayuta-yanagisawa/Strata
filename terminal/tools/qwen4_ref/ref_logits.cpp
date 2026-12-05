// tools/qwen4_ref/ref_logits.cpp - llama.cpp's answer for a list of token ids: after the prompt, the top logits at the last position, then
// a greedy continuation, one line per step ("step <i> pos <p> top <id>:<logit> ..."), for comparing with `strata generate`.
//
//   qwen4-ref MODEL.gguf "id,id,..."|@IDS_FILE [--new N] [--threads T] [--top K] [--dump FILE [--dump-from P]] [--layer-inp L,L,... --layer-inp-file FILE]
//
// --dump FILE: the logits of the prompt positions from P (default 0) as float32 rows (n_vocab each), row i = the prediction
// after token P + i.  A long prompt is read in batches of 512 tokens.
// --layer-inp L,L,... --layer-inp-file FILE: the inputs of those layers (llama_get_embeddings_layer_inp: what a DFlash drafter reads from its
// target; layer L's input is layer L - 1's output) for the prompt's positions: int32 n_layers, n_tokens, n_embd, the layer ids, then per layer
// n_tokens rows of n_embd float32.  The prompt must fit one batch of 512 tokens.
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: qwen4-ref MODEL.gguf \"id,id,...\" [--new N] [--threads T] [--top K]\n");
        return 2;
    }
    int n_new = 16, threads = 8, top = 5;
    const char* dump = nullptr;
    int dump_from = 0;
    std::vector<int> inp_layers;
    const char* inp_file = nullptr;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--new")) n_new = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--threads")) threads = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--top")) top = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--dump")) dump = argv[i + 1];
        else if (!std::strcmp(argv[i], "--dump-from")) dump_from = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--layer-inp-file")) inp_file = argv[i + 1];
        else if (!std::strcmp(argv[i], "--layer-inp")) {
            for (const char* p = argv[i + 1]; *p;) {
                char* end = nullptr;
                inp_layers.push_back((int) std::strtol(p, &end, 10));
                if (end == p) break;
                p = *end ? end + 1 : end;
            }
        }
    }
    std::string ids = argv[2];
    if (!ids.empty() && ids[0] == '@') {
        FILE* f = std::fopen(ids.c_str() + 1, "rb");
        if (!f) {
            std::fprintf(stderr, "cannot read %s\n", ids.c_str() + 1);
            return 2;
        }
        ids.clear();
        char buf[65536];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) ids.append(buf, n);
        std::fclose(f);
    }
    std::vector<llama_token> toks;
    for (const char* p = ids.c_str(); *p;) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        toks.push_back((llama_token) v);
        p = *end ? end + 1 : end;
    }
    if (toks.empty()) {
        std::fprintf(stderr, "no token ids\n");
        return 2;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    // The ids are given, so the splitting rule is never used: a file whose rule this llama.cpp does not know by name (qwen4, which is the
    // qwen35 split with ignore_merges) is loaded under qwen35's name.
    llama_model_kv_override over[2] = {};
    std::snprintf(over[0].key, sizeof over[0].key, "tokenizer.ggml.pre");
    over[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::snprintf(over[0].val_str, sizeof over[0].val_str, "qwen35");
    mp.kv_overrides = over;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (toks.size() + n_new + 16);
    cp.n_batch = (uint32_t) std::max<size_t>(toks.size(), 512);
    cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = threads;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (inp_file != nullptr && toks.size() > 512) {
        std::fprintf(stderr, "--layer-inp takes a prompt of at most 512 tokens\n");
        return 2;
    }
    if (inp_file != nullptr)
        for (int l : inp_layers) llama_set_embeddings_layer_inp(ctx, (uint32_t) l, true);
    std::vector<int> order(n_vocab);
    llama_token next = 0;
    int pos = (int) toks.size();
    for (int step = 0; step <= n_new; ++step) {
        if (step == 0 && dump) {
            llama_batch all = llama_batch_init((int32_t) toks.size(), 0, 1);
            for (size_t i = 0; i < toks.size(); ++i) {
                all.token[i] = toks[i];
                all.pos[i] = (llama_pos) i;
                all.n_seq_id[i] = 1;
                all.seq_id[i][0] = 0;
                all.logits[i] = (int) i >= dump_from;
            }
            all.n_tokens = (int32_t) toks.size();
            if (llama_decode(ctx, all) != 0) {
                std::fprintf(stderr, "llama_decode failed on the prompt\n");
                return 1;
            }
            FILE* f = std::fopen(dump, "wb");
            if (!f) return 1;
            for (size_t i = (size_t) dump_from; i < toks.size(); ++i) std::fwrite(llama_get_logits_ith(ctx, (int32_t) i), sizeof(float), n_vocab, f);
            std::fclose(f);
            llama_batch_free(all);
        } else {
            llama_batch b = step == 0 ? llama_batch_get_one(toks.data(), (int32_t) toks.size()) : llama_batch_get_one(&next, 1);
            if (llama_decode(ctx, b) != 0) {
                std::fprintf(stderr, "llama_decode failed at step %d\n", step);
                return 1;
            }
        }
        if (step == 0 && inp_file != nullptr) {
            FILE* f = std::fopen(inp_file, "wb");
            if (!f) return 1;
            const int32_t hdr[3] = {(int32_t) inp_layers.size(), (int32_t) toks.size(), llama_model_n_embd(model)};
            std::fwrite(hdr, 4, 3, f);
            std::fwrite(inp_layers.data(), 4, inp_layers.size(), f);
            for (int l : inp_layers) std::fwrite(llama_get_embeddings_layer_inp(ctx, (uint32_t) l), sizeof(float), (size_t) hdr[1] * (size_t) hdr[2], f);
            std::fclose(f);
        }
        const float* lg = llama_get_logits_ith(ctx, -1);
        for (int i = 0; i < n_vocab; ++i) order[i] = i;
        std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](int a, int c) { return lg[a] > lg[c]; });
        std::printf("step %d pos %d top", step, pos + step - 1);
        for (int k = 0; k < top; ++k) std::printf(" %d:%.4f", order[k], lg[order[k]]);
        std::printf("\n");
        std::fflush(stdout);
        next = order[0];
    }
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
