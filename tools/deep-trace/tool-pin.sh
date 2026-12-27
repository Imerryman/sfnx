#!/usr/bin/env bash
# shellcheck disable=SC2034
# NVIDIA Developer Tools Ubuntu 24.04 amd64 package index.
NSYS_VERSION=2025.3.1.90
NSYS_DEB=NsightSystems-linux-cli-public-2025.3.1.90-3582212.deb
NSYS_SHA256=d2484ad0faf6831b11fa0bf73c54232d9ea8beafb50414019e6ba299c4ed5718
NSYS_URL=https://developer.download.nvidia.com/devtools/repos/ubuntu2404/amd64/$NSYS_DEB
NSYS_EULA_SHA256=49c2c6bc4bafe00abb32926155835f1efcf88bae3e385ee15f7a74ffe37ebe6f
NSYS_PREFIX=opt/nvidia/nsight-systems-cli/2025.3.1
NSYS_CUPTI=libcupti.so.12.9

nsys_version_ok() {
    grep -Eq "NVIDIA Nsight Systems version ${NSYS_VERSION//./\\.}([ -]|$)" "$1"
}
