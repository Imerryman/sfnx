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
# The CUDA worker also executes host CPU code. Target the card host's Broadwell CPU in both builds.
portable=(-DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=OFF
    -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON
    -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_BF16=OFF
    -DGGML_AVX512_VNNI=OFF -DGGML_AVX_VNNI=OFF
    -DGGML_AMX_TILE=OFF -DGGML_AMX_INT8=OFF -DGGML_AMX_BF16=OFF
    -DCMAKE_C_FLAGS=-march=broadwell -DCMAKE_CXX_FLAGS=-march=broadwell)
if [[ "$backend" == sm70 ]]; then
    portable+=(-DCMAKE_CUDA_FLAGS=-Xcompiler=-march=broadwell)
fi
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
    rm -f "$source_dir/.git/sfnx-mtmd-patches"
fi
patches=("$root/vision"/mtmd-deepseek41v-{fit,attention,fused,batch}.patch)
patch_digest=$(sha256sum "${patches[@]}" | sha256sum)
if [[ ! -f "$source_dir/.git/sfnx-mtmd-patches" ||
      $(cat "$source_dir/.git/sfnx-mtmd-patches") != "$revision $patch_digest" ]]; then
    # The generated checkout belongs to this worker. Restore only patched
    # source files so successive versions of overlapping patches apply cleanly.
    mapfile -t patched_paths < <(git -C "$source_dir" apply --numstat "${patches[@]}" | cut -f3 | sort -u)
    if (( ${#patched_paths[@]} == 0 )); then
        printf 'no source paths in the mtmd patches\n' >&2
        exit 1
    fi
    git -C "$source_dir" restore --source="$revision" --staged --worktree -- "${patched_paths[@]}"
    for patch in "${patches[@]}"; do
        git -C "$source_dir" apply "$patch"
    done
    printf '%s %s\n' "$revision" "$patch_digest" > "$source_dir/.git/sfnx-mtmd-patches"
fi
kernel="$source_dir/ggml/src/ggml-cuda/sfnx-ds41-attention.cuh"
if ! cmp -s "$root/vision/ds41-attention.cuh" "$kernel"; then
    cp "$root/vision/ds41-attention.cuh" "$kernel"
fi
cmake -S "$source_dir" -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_MTMD=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_APP=OFF -DMTMD_VIDEO=OFF "${cuda[@]}" "${portable[@]}"
cmake --build "$build_dir" --parallel "${DS41_VISION_JOBS:-4}" --target mtmd
"${CXX:-c++}" -O2 -march=broadwell -std=c++17 -DSFNX_DS41_VISION \
    -I"$source_dir/include" -I"$source_dir/ggml/include" -I"$source_dir/tools/mtmd" \
    "$root/vision/sfnx_vision.cpp" -o "$worker" \
    "${link[@]}" -L"$build_dir/bin" -Wl,-rpath,"$build_dir/bin" -lmtmd -lllama -lggml -lggml-base -lggml-cpu -pthread
if [[ "$backend" == cpu ]]; then
    ln -sfn sfnx-vision-ds41-cpu "$root/bin/sfnx-vision-ds41"
fi
