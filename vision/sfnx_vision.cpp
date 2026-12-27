// vision/sfnx_vision.cpp - the image encoder of sFNX's picture path: llama.cpp's mtmd and the model's mmproj. From Strata's
// tools/vision/strata_vision.cpp (MIT, front/LICENSE), built against llama.cpp/ (the llama.cpp sFNX is checked against).
//
// Turns an image into the embeddings the text model reads in place of its <|image_pad|> tokens, with llama.cpp's
// mtmd library and the model's mmproj file (vision encoder + projector).  The engine does the rest: it places the
// rows at the image's pad tokens and gives them their 2-D M-RoPE positions (see --serve GENI in generate.cpp).
//
//   sfnx-vision --mmproj <mmproj.gguf> --model <text model .gguf, first split> [--gpu] [--threads N]
//                 [--max-tokens N] [--min-tokens N] [--flash-attn on|off|auto]
// Flash attention defaults to auto, and to off on the CPU when ggml is built with AVX-512 (see main).
//
// Resident: prints "READY <n_embd>", then per stdin line
//   ENC <image path> <output path>   ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//   QUIT
// The output file is  int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd}  then float32 [n_tokens][n_embd],
// row i at grid position (x = i % nx, y = i / nx); a model without M-RoPE gets one row (nx = n_tokens, ny = 1).  The text model is opened vocab-only (no weights).
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "gguf_meta.h"
#include "gpu_arch.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <array>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#elif defined(STRATA_VISION_HIP)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

// the GPU architectures ggml-hip printed while it started ("  Device 0: ..., gfx1201:sramecc-:xnack- (0x1201), ...")
std::vector<std::string> g_gfx;

#ifdef SFNX_DS41_VISION
mtmd_helper_bitmap_wrapper read_picture(const mtmd_context* ctx, const std::string& path, std::string& err) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return {};
    const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(file)), {});
    const auto opt = mtmd_helper_init_opt_default();
    mtmd_helper_media_meta meta{};
    if (bytes.empty() || mtmd_helper_get_media_meta(bytes.data(), bytes.size(), opt, &meta) ||
        meta.type != MTMD_HELPER_MEDIA_TYPE_IMAGE || !meta.width || !meta.height)
        return {};
    constexpr uint32_t max_side = 65536;
    constexpr uint64_t max_pixels = 64ull << 20;
    if (meta.width > max_side || meta.height > max_side || uint64_t(meta.width) * meta.height > max_pixels) {
        err = "image dimensions exceed the decode limit";
        return {};
    }
    return mtmd_helper_bitmap_init_from_buf(ctx, bytes.data(), bytes.size(), false, opt);
}
#endif

std::string write_rows(const std::string& out, int n, int nx, int ny, int width, const float* rows) {
#if defined(_WIN32)
    std::string temporary = out + ".tmp." + std::to_string(STRATA_GETPID());
    FILE* file = std::fopen(temporary.c_str(), "wb");
#else
    std::string temporary = out + ".tmp.XXXXXX";
    const int fd = mkstemp(temporary.data());
    if (fd < 0) return "cannot create a temporary file for " + out;
    FILE* file = fdopen(fd, "wb");
    if (!file) close(fd);
#endif
    std::string err;
    if (!file) err = "cannot write " + temporary;
    else {
        const int32_t hdr[5] = {0x31455653, n, nx, ny, width};
        const bool ok = std::fwrite(hdr, sizeof hdr, 1, file) == 1 &&
                        std::fwrite(rows, sizeof(float) * size_t(width), size_t(n), file) == size_t(n);
        const int closed = std::fclose(file);
        if (!ok || closed) err = "short write to " + temporary;
        else if (std::rename(temporary.c_str(), out.c_str())) err = "cannot rename the temporary file to " + out;
    }
    if (!err.empty()) std::remove(temporary.c_str());
    return err;
}

void quiet_log(ggml_log_level level, const char* text, void*) {
    if (level == GGML_LOG_LEVEL_INFO && std::strstr(text, "Device ") != nullptr) {
        const std::string gfx = strata_gfx_in(text);
        if (!gfx.empty()) g_gfx.push_back(gfx);
    }
    if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

// "ENC <image> <out>": paths may contain spaces, so the image path ends at the last " " before the output path;
// the server always writes paths without spaces, but a user calling the tool by hand might not
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

// whether the started backends hold a GPU: without one, mtmd quietly reads on the CPU
bool have_gpu_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto type = ggml_backend_dev_type(ggml_backend_dev_get(i));
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) return true;
    }
    return false;
}

#ifdef SFNX_DS41_VISION
int tokenize_image(mtmd_context* ctx, mtmd_input_chunks* chunks, const mtmd_bitmap* bitmap) {
    const mtmd_input_part part{nullptr, bitmap};
    const mtmd_input_part* parts[] = {&part};
    return mtmd_tokenize_from_parts(ctx, chunks, parts, 1, false);
}

constexpr int crop_rows = 256;

const mtmd_input_chunk* pair_chunk(mtmd_context* ctx, mtmd_input_chunks* chunks, const mtmd_bitmap* bitmap) {
    if (!bitmap || tokenize_image(ctx, chunks, bitmap) != 0 || mtmd_input_chunks_size(chunks) != 1) return nullptr;
    const auto* chunk = mtmd_input_chunks_get(chunks, 0);
    const auto n = mtmd_input_chunk_get_n_tokens(chunk);
    return mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE && n >= 4 && n <= crop_rows ? chunk : nullptr;
}

// PAIR uses four space-free paths. A refusal keeps the regular ENC path available.
std::string pair_encode(mtmd_context* ctx, const std::array<const mtmd_bitmap*, 2>& pictures,
                        const std::array<std::string, 2>& outputs, int width) {
    std::array<mtmd::input_chunks_ptr, 2> chunks = {
        mtmd::input_chunks_ptr(mtmd_input_chunks_init()), mtmd::input_chunks_ptr(mtmd_input_chunks_init())};
    std::array<const mtmd_input_chunk*, 2> entries{};
    mtmd::batch_ptr batch(mtmd_batch_init(ctx));
    for (size_t i = 0; i < entries.size(); ++i) {
        entries[i] = pair_chunk(ctx, chunks[i].get(), pictures[i]);
        if (!entries[i] || mtmd_batch_add_chunk(batch.get(), entries[i]) != 0) return "SKIP incompatible crops";
    }
    if (mtmd_batch_encode(batch.get()) != 0) return "ERR crop batch failed";
    std::string reply = "PAIR_OK";
    for (size_t i = 0; i < entries.size(); ++i) {
        const int n = int(mtmd_input_chunk_get_n_tokens(entries[i]));
        const float* rows = mtmd_batch_get_output_embd(batch.get(), entries[i]);
        if (!rows || !std::all_of(rows, rows + size_t(n) * width, [](float row) { return std::isfinite(row); }))
            return "ERR invalid crop batch output";
        if (!outputs[i].empty()) {
            if (auto err = write_rows(outputs[i], n, n, 1, width, rows); !err.empty()) return "ERR " + err;
        }
        reply += " " + std::to_string(n);
    }
    return reply;
}

std::string read_pair(mtmd_context* ctx, const std::string& line, int width) {
    const auto start = std::chrono::steady_clock::now();
    std::istringstream input(line);
    std::array<std::string, 2> paths, outputs;
    std::string extra;
    if (!(input >> paths[0] >> outputs[0] >> paths[1] >> outputs[1]) || input >> extra ||
        outputs[0] == outputs[1]) return "ERR expected two distinct crop output paths";
    std::string err;
    auto first = read_picture(ctx, paths[0], err);
    auto second = read_picture(ctx, paths[1], err);
    mtmd::bitmap_ptr first_bitmap(first.bitmap), second_bitmap(second.bitmap);
    if (first.video_ctx) mtmd_helper_video_free(first.video_ctx);
    if (second.video_ctx) mtmd_helper_video_free(second.video_ctx);
    auto reply = pair_encode(ctx, {first_bitmap.get(), second_bitmap.get()}, outputs, width);
    if (reply.rfind("PAIR_OK ", 0) == 0) {
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
        reply += " " + std::to_string(ms.count());
    }
    return reply;
}

// Comparison mode records the actual pixel tensor supplied to patch projection.
struct PixelTrace {
    std::string path;
    bool saved = false;
};

bool trace_pixels(ggml_tensor* node, bool ask, void* user) {
    auto& trace = *static_cast<PixelTrace*>(user);
    if (trace.path.empty() || trace.saved) return !ask;
    for (auto* src : node->src) {
        if (!src || std::strcmp(src->name, "inp_raw")) continue;
        if (ask) return true;
        if (src->type != GGML_TYPE_F32 || src->ne[2] != 3 || src->ne[3] != 1) return false;
        std::vector<float> pixels(ggml_nelements(src));
        ggml_backend_tensor_get(src, pixels.data(), 0, ggml_nbytes(src));
        FILE* f = std::fopen(trace.path.c_str(), "wb");
        if (!f) return false;
        const int32_t dims[] = {int32_t(src->ne[0]), int32_t(src->ne[1])};
        const bool wrote = std::fwrite(dims, sizeof dims, 1, f) == 1 &&
                           std::fwrite(pixels.data(), sizeof(float), pixels.size(), f) == pixels.size();
        trace.saved = std::fclose(f) == 0 && wrote;
        return trace.saved;
    }
    return !ask;
}
#endif

// The legacy workers use the text model's tokenizer for the image marker.
#ifndef SFNX_DS41_VISION
int tokenize_image(mtmd_context* ctx, mtmd_input_chunks* chunks, const mtmd_bitmap* bitmap) {
    const std::string marker = mtmd_default_marker();
    const mtmd_input_text txt{marker.c_str(), marker.size(), false, true};
    const mtmd_bitmap* images[] = {bitmap};
    return mtmd_tokenize(ctx, chunks, &txt, images, 1);
}
#endif

}  // namespace

int main(int argc, char** argv) {
#if defined(_WIN32) && defined(STRATA_VISION_HIP)
    // hipblas.dll is delay-loaded (tools/vision/CMakeLists.txt): it and the ROCm DLLs behind it (rocblas.dll finds its kernel
    // library and ../.kpack beside itself) stay in rocm\bin of the engine package, which is not on the DLL search path of a
    // program started with nothing but System32 in PATH.  Put that folder on it before the first call.
    {
        wchar_t exe[MAX_PATH];
        const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
        std::wstring dir(exe, n);
        const size_t cut = dir.find_last_of(L"\\/");
        if (cut != std::wstring::npos) {
            dir.resize(cut);
            const std::wstring rocm = dir + L"\\rocm\\bin";
            if (GetFileAttributesW(rocm.c_str()) != INVALID_FILE_ATTRIBUTES) SetDllDirectoryW(rocm.c_str());
        }
    }
#endif
    std::string mmproj, model;
    bool gpu = false;
    int threads = 0, max_tokens = 0, min_tokens = 0;
    llama_flash_attn_type fa = LLAMA_FLASH_ATTN_TYPE_AUTO;
    bool fa_given = false;
#ifdef SFNX_DS41_VISION
    bool dump_pixels = false, fused_attention = false, batch_crops = false;
    PixelTrace pixels;
#endif
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();
        else if (a == "--gpu") gpu = true;
#ifdef SFNX_DS41_VISION
        else if (a == "--trace-pixels") dump_pixels = true;
        else if (a == "--fused-attention") fused_attention = true;
        else if (a == "--batch-crops") batch_crops = true;
#endif
        else if (a == "--version") {
#ifdef STRATA_VISION_HIP
            std::printf("sfnx-vision hip (GPU architectures: %s)\n", STRATA_VISION_HIP_ARCHS);
#elif defined(STRATA_VISION_METAL)
            std::printf("sfnx-vision metal\n");
#elif defined(STRATA_VISION_SYCL)
            std::printf("sfnx-vision sycl (Intel GPU)\n");
#else
            std::printf("sfnx-vision\n");
#endif
            return 0;
        }
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--min-tokens") min_tokens = std::atoi(next().c_str());   // mtmd image_min_tokens (#767)
        else if (a == "--flash-attn") {   // FA keeps K and V in FP16; off = the attention in FP32
            const std::string v = next();
            fa = v == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : v == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                                                        : LLAMA_FLASH_ATTN_TYPE_AUTO;
            fa_given = true;
        }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
#ifdef SFNX_DS41_VISION
    if (mmproj.empty() || max_tokens > 1024 || (batch_crops && (dump_pixels || min_tokens > crop_rows))) {
        std::fprintf(stderr, "usage: sfnx-vision-ds41 --mmproj <mmproj.gguf> [--gpu] [--threads N] "
                             "[--max-tokens N<=1024] [--trace-pixels] [--fused-attention] [--batch-crops]\n");
        return 2;
    }
#else
    if (mmproj.empty() || model.empty()) {
        std::fprintf(stderr, "usage: sfnx-vision --mmproj <mmproj.gguf> --model <model.gguf> [--gpu] [--threads N] "
                             "[--max-tokens N] [--min-tokens N] [--flash-attn on|off|auto]\n");
        return 2;
    }
#endif
    // On the CPU the GPU stays unseen: a CUDA build otherwise opens a context there (measured: 0.4-0.7 GB of VRAM,
    // 150-260 expert slots less for the engine beside it).  Before anything reaches the CUDA runtime.
    if (!gpu) {
#ifdef _WIN32
        _putenv_s("CUDA_VISIBLE_DEVICES", "-1");
        _putenv_s("HIP_VISIBLE_DEVICES", "-1");
#else
        setenv("CUDA_VISIBLE_DEVICES", "-1", 1);
        setenv("HIP_VISIBLE_DEVICES", "-1", 1);
#endif
    }
    llama_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);
    llama_backend_init();
#if defined(STRATA_VISION_HIP) || defined(STRATA_VISION_SYCL)
#ifdef STRATA_VISION_SYCL
#define STRATA_VISION_BUILT_FOR "Intel GPUs"
#else
#define STRATA_VISION_BUILT_FOR STRATA_VISION_HIP_ARCHS
#endif
    if (gpu) {
        // The AMD / Intel GPU reader: starting the backends prints the GPU line.  With --gpu and no GPU, mtmd would quietly use the CPU
        // (a second, slower CPU reader inside the HIP program), and a card the build has no code for would abort at its first
        // kernel.  Both end here with a line the server reads: it then starts the CPU reader (serve/server.py, Vision._start).
        if (!have_gpu_device()) {
            std::printf("ERR this picture reader found no GPU (it was built for: %s)\n", STRATA_VISION_BUILT_FOR);
            std::fflush(stdout);
            return 3;
        }
#ifdef STRATA_VISION_HIP
        const char* check = std::getenv("STRATA_VISION_ARCH_CHECK");
        if (!g_gfx.empty() && (check == nullptr || std::atoi(check) != 0) &&
            !strata_arch_listed(STRATA_VISION_HIP_ARCHS, g_gfx.front())) {
            std::printf("ERR this GPU (%s) is not in the picture reader's build (%s)\n", g_gfx.front().c_str(),
                        STRATA_VISION_HIP_ARCHS);
            std::fflush(stdout);
            return 3;
        }
#endif
    }
#endif
#ifdef STRATA_VISION_METAL
    if (gpu) {
        // The Mac: the same program reads on the GPU (--gpu, ggml's Metal backend) or on the CPU.  With --gpu and no Metal device (a
        // virtual machine without a GPU, say), mtmd would quietly use the CPU, which reads a picture in ~50 s: say so instead, and
        // the server starts the program again without --gpu (serve/server.py, Vision._start) with one log line.
        if (!have_gpu_device()) {
            std::printf("ERR this Mac has no Metal GPU for the picture reader\n");
            std::fflush(stdout);
            return 3;
        }
    }
#endif
#if !defined(STRATA_VISION_HIP) && !defined(STRATA_VISION_SYCL) && !defined(STRATA_VISION_METAL)
    if (gpu && !have_gpu_device()) {
        // the CUDA reader (llama.cpp's libraries built with CUDA): with --gpu and no usable card (the libraries
        // built without CUDA, or the card hidden), mtmd would quietly read on the CPU. The server then starts the CPU
        // reader with a log line
        std::printf("ERR this picture reader found no CUDA GPU (are llama.cpp's libraries built with CUDA?)\n");
        std::fflush(stdout);
        return 3;
    }
#endif

    const auto load_t0 = std::chrono::steady_clock::now();
#if !defined(_WIN32) && !defined(__APPLE__)   // macOS has no posix_fadvise
    // ask the OS for the projector file up front (128 KiB steps) so the loader's sequential reads find it cached;
    // STRATA_READ_AHEAD=0 turns it off, as in the engine
    if (const char* ra = std::getenv("STRATA_READ_AHEAD"); ra == nullptr || std::atoi(ra) != 0) {
        const int fd = open(mmproj.c_str(), O_RDONLY);
        if (fd >= 0) {
            const off_t n = lseek(fd, 0, SEEK_END);
            for (off_t at = 0; at < n; at += (off_t) (128 << 10))
                (void) posix_fadvise(fd, at, std::min<off_t>((off_t) (128 << 10), n - at), POSIX_FADV_WILLNEED);
            close(fd);
        }
    }
#endif
    // the vocabulary and header only: the weights (and their tensor types, which can be Strata-private ones such as
    // Gyro's TQK6 / TQK7) are never touched - see gguf_meta.h
#ifdef SFNX_DS41_VISION
    llama_model* text = nullptr;  // the entire DS41 image block comes from mtmd
    const gguf_init_params gp{true, nullptr};
    gguf_context* meta = gguf_init_from_file(mmproj.c_str(), gp);
    const int64_t type = meta ? gguf_find_key(meta, "clip.projector_type") : -1;
    const bool ds41 = type >= 0 && gguf_get_kv_type(meta, type) == GGUF_TYPE_STRING &&
                     std::strcmp(gguf_get_val_str(meta, type), "deepseek41v") == 0;
    if (meta) gguf_free(meta);
    if (!ds41) { std::printf("ERR expected a deepseek41v mmproj\n"); std::fflush(stdout); return 1; }
#else
    std::string how;
    llama_model* text = strata_open_text_model(model, &how);
    if (!text) { std::printf("ERR cannot open the text model %s (%s)\n", model.c_str(), how.c_str()); std::fflush(stdout); return 1; }
#endif

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu;
    cp.print_timings = false;
    cp.warmup = false;
#ifdef SFNX_DS41_VISION
    if (dump_pixels) {
        cp.cb_eval = trace_pixels;
        cp.cb_eval_user_data = &pixels;
    }
#endif
    // On the CPU "auto" turns flash attention on.  ggml's fast (tiled) CPU kernel for it needs the head size, 72 in this
    // encoder, to be a multiple of the vector width: 8 floats with AVX2 (the release builds), 16 with AVX-512 (a build
    // from source on a CPU that has it), where ggml falls back to a kernel that is several times slower and accumulates
    // in FP16.  A 1024x1024 picture on a Ryzen 7 7700X, 8 threads: AVX2 8-10 s with it, 14-15 s without; AVX-512 44 s
    // with it (26% off the FP32 attention's output), 13 s without.
#ifdef SFNX_DS41_VISION
    // A 64-wide head can use tiled attention on Volta and on the CPU.
    if (!fa_given) fa = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if ((fused_attention || batch_crops) && fa_given && fa != LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        std::fprintf(stderr, "fused attention and crop batching require --flash-attn off when specified\n");
        return 2;
    }
    if (fused_attention || batch_crops) fa = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (fused_attention) {
        cp.ds41_fused_attention = gpu;
        std::fprintf(stderr, "sfnx-vision: %s\n", gpu ? "compensated CUDA attention requested"
                                                           : "using blocked FP32 attention on CPU");
    }
#else
    if (!gpu && !fa_given && ggml_cpu_has_avx512()) fa = LLAMA_FLASH_ATTN_TYPE_DISABLED;
#endif
    cp.flash_attn_type = fa;
    // on the CPU without --threads: one per core (mtmd's own default is 4 threads)
    // (at most 16: a 256-thread server does not need 128 encoder threads; --threads overrides)
    if (threads <= 0 && !gpu) threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    if (threads > 0) cp.n_threads = threads;
#ifdef SFNX_DS41_VISION
    // mtmd applies a smaller heuristic cap when a caller leaves this unset.
    cp.image_max_tokens = max_tokens > 0 ? max_tokens : 1024;
#else
    if (max_tokens > 0) cp.image_max_tokens = max_tokens;
#endif
    if (min_tokens > 0) cp.image_min_tokens = min_tokens;
    mtmd_context* ctx = mtmd_init_from_file(mmproj.c_str(), text, cp);
    if (!ctx || !mtmd_support_vision(ctx)) {
        std::printf("ERR cannot load the vision encoder %s\n", mmproj.c_str());
        std::fflush(stdout);
        return 1;
    }
    std::fprintf(stderr, "sfnx-vision: model files loaded in %.1f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count());
    // a vocab-only model reports no hparams, so the width comes from the projector: its output is the model's input
    int n_embd = 0;
    {
        gguf_init_params gp{true, nullptr};
        gguf_context* gg = gguf_init_from_file(mmproj.c_str(), gp);
        const int64_t k = gg ? gguf_find_key(gg, "clip.vision.projection_dim") : -1;
        if (k >= 0) n_embd = (int) gguf_get_val_u32(gg, k);
        if (gg) gguf_free(gg);
    }
    if (n_embd <= 0) { std::printf("ERR the vision encoder has no projection_dim\n"); std::fflush(stdout); return 1; }
    // Warm up at the LARGEST picture before READY: the encoder's GPU work buffers are allocated now, not at the first
    // real picture.  The server starts this process before the engine, so the engine sizes its expert cache from
    // what is really left; allocating ~1 GB later, on a GPU the engine has filled, made Windows page GPU memory and
    // the engine crawl to a standstill.  (A square image well above any cap; mtmd scales it to the token limit.)
    // On the CPU there is no VRAM to reserve, and the warm-up would only delay the engine's start by one encode
    // (~6 s at 1,024 tokens).
    if (!gpu) std::fprintf(stderr, "sfnx-vision: on the CPU, %d threads, no warm-up\n", threads);
    else {
        const auto warm_t0 = std::chrono::steady_clock::now();
        const uint32_t shapes[][2] = {{2048, 2048},
#ifdef SFNX_DS41_VISION
                                      // The newline overhead is smallest on a very wide image.
                                      {16384, 14},
#endif
        };
        for (const auto& shape : shapes) {
            const auto [w, h] = shape;
            std::vector<unsigned char> rgb(size_t(w) * h * 3, 128);
            mtmd_bitmap* bm = mtmd_bitmap_init(w, h, rgb.data());
            mtmd_input_chunks* chunks = mtmd_input_chunks_init();
            int warm_tokens = 0;
            if (bm && tokenize_image(ctx, chunks, bm) == 0) {
                for (size_t c = 0; c < mtmd_input_chunks_size(chunks); ++c) {
                    const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
                    if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE && mtmd_encode_chunk(ctx, ch) == 0)
                        warm_tokens = (int) mtmd_input_chunk_get_n_tokens(ch);
                }
            }
            mtmd_input_chunks_free(chunks);
            if (bm) mtmd_bitmap_free(bm);
#ifdef SFNX_DS41_VISION
            if (!warm_tokens) {
                std::printf("ERR DeepSeek encoder warmup failed at %u x %u\n", w, h);
                std::fflush(stdout);
                return 1;
            }
#endif
            std::fprintf(stderr, "sfnx-vision: warmed up at %d image tokens in %.1f s\n", warm_tokens,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_t0).count());
        }
    }
#ifdef SFNX_DS41_VISION
    if (gpu && batch_crops) {
        const uint32_t side = 630;
        std::vector<unsigned char> rgb(size_t(side) * side * 3, 128);
        mtmd::bitmap_ptr crop(mtmd_bitmap_init(side, side, rgb.data()));
        const auto warm = pair_encode(ctx, {crop.get(), crop.get()}, {}, n_embd);
        if (warm.rfind("PAIR_OK ", 0) != 0) {
            std::printf("ERR crop batch warmup failed: %s\n", warm.c_str());
            return 1;
        }
        std::fprintf(stderr, "sfnx-vision: warmed crop batch %s\n", warm.c_str() + 8);
    }
#endif
    std::printf("READY %d\n", n_embd);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
#ifdef SFNX_DS41_VISION
        if (batch_crops && line.rfind("PAIR ", 0) == 0) {
            const auto reply = read_pair(ctx, line.substr(5), n_embd);
            std::printf("%s\n", reply.c_str());
            std::fflush(stdout);
            continue;
        }
#endif
        std::string img, out;
        if (!parse_enc(line, img, out)) { std::printf("ERR expected: ENC <image> <output>\n"); std::fflush(stdout); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        std::string err;
#ifdef SFNX_DS41_VISION
        auto bw = read_picture(ctx, img, err);
#else
        auto bw = mtmd_helper_bitmap_init_from_file(ctx, img.c_str(), false, mtmd_helper_init_opt_default());
#endif
        if (!bw.bitmap) {
            if (err.empty()) err = "cannot read the image " + img;
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const mtmd_input_chunk* ichunk = nullptr;
        if (tokenize_image(ctx, chunks, bw.bitmap) != 0) err = "the image could not be preprocessed";
        for (size_t c = 0; err.empty() && c < mtmd_input_chunks_size(chunks); ++c) {
            const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) ichunk = ch;
        }
        if (err.empty() && !ichunk) err = "no image chunk";
#ifdef SFNX_DS41_VISION
        if (dump_pixels) pixels = {out + ".pixels", false};
#endif
        if (err.empty() && mtmd_encode_chunk(ctx, ichunk) != 0) err = "the vision encoder failed";
#ifdef SFNX_DS41_VISION
        if (err.empty() && dump_pixels && !pixels.saved) err = "could not record the input pixel tensor";
#endif
        if (err.empty()) {
            const mtmd_image_tokens* it = mtmd_input_chunk_get_tokens_image(ichunk);
            const int n = (int) mtmd_input_chunk_get_n_tokens(ichunk);
            // the grid from the decoder positions (nx/ny getters are deprecated): x and y of the last token. A model
            // without M-RoPE places its cells one after another (Pixtral's rows with [IMG_BREAK] rows between): one row
            int nx = n, ny = 1;
            if (n > 0 && mtmd_decode_use_mrope(ctx)) {
                const auto last = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) n - 1);
                nx = int(last.x) + 1;
                ny = int(last.y) + 1;
            }
            if (nx * ny != n) err = "the image grid is not rectangular (" + std::to_string(n) + " tokens)";
            const float* rows = mtmd_get_output_embd(ctx);
#ifdef SFNX_DS41_VISION
            if (fused_attention && err.empty() &&
                (!rows || !std::all_of(rows, rows + size_t(n) * n_embd, [](float row) { return std::isfinite(row); })))
                err = "non-finite output in fused attention mode";
#endif
            if (err.empty()) err = write_rows(out, n, nx, ny, n_embd, rows);
            if (err.empty()) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("OK %d %d %d %.0f\n", n, nx, ny, ms);
            }
        }
        if (!err.empty()) std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bw.bitmap);
        if (bw.video_ctx) mtmd_helper_video_free(bw.video_ctx);
    }
    mtmd_free(ctx);
    llama_model_free(text);
    llama_backend_free();
    return 0;
}
