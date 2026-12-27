#!/usr/bin/env bash
set -euo pipefail

# Keep the DeepSeek worker independent of the Qwen mtmd build.
revision=525dba5653262812d0a607e9ef1d81a9c74a2fee
root=$(cd "$(dirname "$0")/.." && pwd)
work="$root/build/ds41-mtmd"
source_dir="$work/llama"
case "${1:-cpu}" in
    cpu) backend=cpu; cuda=(-DGGML_CUDA=OFF) ;;
    cuda)
        backend=sm70
        cuda=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70)
        ;;
    *) printf 'usage: %s [cpu|cuda]\n' "$0" >&2; exit 2 ;;
esac
build_dir="$work/$backend"
worker="$root/bin/sfnx-vision-ds41-$backend"
link=()
if [[ "$backend" == sm70 && -n "${DS41_VISION_CUDA_DRIVER_LINK_DIR:-}" ]]; then
    # The hosted compile can link against CUDA's stub without searching it at runtime.
    link=(-Wl,-rpath-link,"${DS41_VISION_CUDA_DRIVER_LINK_DIR}")
fi
mkdir -p "$source_dir" "$root/bin"
if [[ ! -e "$source_dir/.git" ]]; then
    git -C "$source_dir" init -q
fi
if ! git -C "$source_dir" cat-file -e "$revision^{commit}" 2>/dev/null; then
    git -C "$source_dir" fetch -q --depth=1 https://github.com/ggml-org/llama.cpp.git "$revision"
fi
if [[ $(git -C "$source_dir" rev-parse --verify HEAD 2>/dev/null || true) != "$revision" ]]; then
    git -C "$source_dir" checkout --detach "$revision"
fi
for patch in "$root/vision"/mtmd-deepseek41v-{fit,attention,fused,batch}.patch; do
    if ! git -C "$source_dir" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$source_dir" apply "$patch"
    fi
done
cp "$root/vision/ds41-attention.cuh" "$source_dir/ggml/src/ggml-cuda/sfnx-ds41-attention.cuh"
cmake -S "$source_dir" -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_MTMD=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_APP=OFF -DMTMD_VIDEO=OFF "${cuda[@]}"
cmake --build "$build_dir" --parallel "${DS41_VISION_JOBS:-4}" --target mtmd
"${CXX:-c++}" -O2 -std=c++17 -DSFNX_DS41_VISION \
    -I"$source_dir/include" -I"$source_dir/ggml/include" -I"$source_dir/tools/mtmd" \
    "$root/vision/sfnx_vision.cpp" -o "$worker" \
    "${link[@]}" -L"$build_dir/bin" -Wl,-rpath,"$build_dir/bin" -lmtmd -lllama -lggml -lggml-base -lggml-cpu -pthread
if [[ "$backend" == cpu ]]; then
    ln -sfn sfnx-vision-ds41-cpu "$root/bin/sfnx-vision-ds41"
fi
