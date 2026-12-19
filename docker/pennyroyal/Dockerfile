# syntax=docker/dockerfile:1
# Fedora preserves the qualified GCC 15 paths; the host can run any compatible
# Linux distribution with Docker and the NVIDIA Container Toolkit.
FROM registry.fedoraproject.org/fedora:44 AS base
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
COPY docker/pennyroyal/cuda-fedora44.repo /etc/yum.repos.d/cuda-fedora44.repo
RUN dnf install -y --setopt=install_weak_deps=False --nodocs \
      ca-certificates curl-minimal git gcc15 gcc15-c++ make ninja-build \
      libaio-devel liburing-devel numactl libibverbs \
      libsndfile ffmpeg-free \
      cuda-nvcc-13-4-13.4.92-1 cuda-libraries-devel-13-4-13.4.3-1 cuda-driver-devel-13-4-13.4.92-1 \
      shadow-utils \
    && dnf clean all \
    && useradd --uid 1000 --create-home penny \
    && git config --system --add safe.directory /opt/pennyroyal
ENV CUDA_HOME=/usr/local/cuda-13.4 \
    CUDACXX=/usr/local/cuda-13.4/bin/nvcc \
    CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 CUDAHOSTCXX=/usr/bin/g++-15 \
    NVCC_CCBIN=/usr/bin/g++-15 \
    TORCH_CUDA_ARCH_LIST="8.6 8.9 12.0+PTX" \
    PATH=/opt/pennyroyal/.venv/bin:/usr/local/cuda-13.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64 \
    UV_PYTHON_INSTALL_DIR=/opt/python UV_NO_CACHE=1 UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PENNY_BUILD_JOBS=4 MAX_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4 \
    CARGO_BUILD_JOBS=4 FLASHINFER_NINJA_JOBS=4 FLASHINFER_NVCC_THREADS=1 \
    TORCHINDUCTOR_COMPILE_THREADS=4 \
    CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_INCREMENTAL=0

FROM base AS build
ARG SOURCE_REVISION
ARG SOURCE_REPOSITORY=https://github.com/jpezzulli/sglang-rtxpro6000.git
# The base above carries only what the serving image runs on: the compilers,
# CUDA headers and Ninja that runtime JIT needs, and the NIXL/multimedia
# runtime libraries. These build-only tools are installed after the stage
# split, so they never propagate into the final image: CMake, Meson and
# pkg-config for the NIXL/PLE source builds, Rust and Cargo for the Rust
# wheels and reader, uv to create the venv below, the protobuf compiler and
# findutils. OpenSSL headers are also needed in the runtime for HiCache JIT.
RUN dnf install -y --setopt=install_weak_deps=False --nodocs \
      cmake meson pkgconf-pkg-config openssl-devel protobuf-compiler \
      rust cargo uv findutils \
    && dnf clean all
# The checkout precedes the install so the pins come from the source being built.
# WORKDIR creates the directory `git init` needs - nothing else makes it, and the
# venv is created inside it afterwards. Shallow Git metadata is what lets the
# existing namespace helper identify the source without inventing an identity.
WORKDIR /opt/pennyroyal
RUN [[ "$SOURCE_REVISION" =~ ^[0-9a-f]{40}$ ]] \
    && git -C /opt/pennyroyal init \
    && git -C /opt/pennyroyal remote add origin "$SOURCE_REPOSITORY" \
    && git -C /opt/pennyroyal fetch --depth=1 origin "$SOURCE_REVISION" \
    && git -C /opt/pennyroyal checkout --detach FETCH_HEAD
# Release dependencies are installed, not resolved. native-baseline.json names
# every distribution of the qualified native environment at its exact version,
# transitive dependencies included, and --no-deps stops a resolver adding or
# moving any of them; the native-only development tools named there stay out of
# the image. Each group is installed from the one index that publishes those exact
# builds and every pin is arbitrary equality, so no base version can admit a
# local-tagged sibling of the build it qualified. The two +cu130 provider pins of
# the FlashInfer cache family are what keep the fused-MoE extension prebuilt; the
# optional cubin wheel is no longer installed, and the packaging step prunes it
# only when an environment still carries it.
RUN uv python install 3.12.13 \
    && uv venv --python 3.12.13 /opt/pennyroyal/.venv \
    && for index in $(.venv/bin/python scripts/pennyroyal/dependency_parity.py indexes); do \
         .venv/bin/python scripts/pennyroyal/dependency_parity.py requirements \
           --index "$index" > /tmp/penny-pins.txt \
         && uv pip install --python .venv/bin/python --no-deps --prerelease=allow \
              --index-url "$index" -r /tmp/penny-pins.txt; \
       done \
    && rm -f /tmp/penny-pins.txt
# Pennyroyal is the one baseline entry that is not a wheel from an index: its
# version comes from the checked-out revision, never from the stale metadata of
# another checkout. Both dependency gates then run, before the compile below can
# be spent. The requirement check reads the metadata closure of what is installed,
# so a retained package that needs an excluded tool fails here instead of after an
# hour of nvcc, and the parity check compares every installed version, naming NIXL
# as the single entry this build still owes because its own step installs it.
RUN export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="0.5.19+g${SOURCE_REVISION:0:12}" \
    && SGLANG_BUILD_RUST_EXTS=_server CARGO_TARGET_DIR=/tmp/penny-cargo uv pip install \
      --python .venv/bin/python --no-deps --no-build-isolation-package sglang -e python \
    && rm -rf /tmp/penny-cargo \
    && .venv/bin/python scripts/pennyroyal/flashinfer/check_dependencies.py \
    && .venv/bin/python scripts/pennyroyal/dependency_parity.py check \
         --pending-source-build
# The Rust tree core is the second half of the Rust runtime, and the editable
# install above cannot build it: rust/mem-cache is its own cargo workspace, on a
# different PyO3 and tch pin than the root workspace, so setup.py's workspace
# discovery never sees it. This step compiles it against the torch already in this
# venv, with the crate's own lock and its bundled 2.13 compatibility header, and
# installs the shared object where
# python/sglang/srt/mem_cache/rust_tree_core/extension.py looks for it, so the
# serving image needs no Cargo at runtime and no source-tree build cache. The
# install above is scoped with SGLANG_BUILD_RUST_EXTS=_server: the recipes never
# select the gRPC encoder or the inkling multimodal bindings, so those two PyO3
# modules stay out of the layer, and cargo still compiles sglang-mm, which _server
# links as an rlib. Running this here, before the compile below, keeps a missing
# crate or header from being discovered an hour into nvcc.
RUN CARGO_TARGET_DIR=/tmp/penny-rust-tree .venv/bin/python \
      scripts/pennyroyal/rust_tree/install.py \
    && rm -rf /tmp/penny-rust-tree
# Package the accepted FlashInfer SM120 source into the image's own FlashInfer
# package and compile the fused-MoE module from those patched headers, exactly
# as the native sequences do. The step hands nvcc the CUDAHOSTCXX above (g++-15)
# as FlashInfer's -ccbin, which reads that setting from CC and would otherwise
# override NVCC_CCBIN with the C driver; the image now builds the C++ and the CUDA
# host side with the same GCC 15. The stock provider wheels stay for the other
# kernels; FlashInfer prefers the package-local module below. Building here is
# what lets a downloaded image run the Next profiles with no rebuild, no
# configurator and no first-launch compilation; the JIT objects stay in the
# build stage. The step also guards one stock include of <sanitizer/...> that the
# gcc15 package above does not ship, which is why the compile needs no sanitizer
# development headers here either. The accepted stack no longer installs the
# flashinfer-cubin wheel (SM12x runs CuTe kernels and the draft uses the SM120f
# provider and the package-local AOT), so this step removes the trtllm-gen cubins
# only when an environment still carries the pinned wheel: the cubins dispatch on
# SM100/103/107 only, no RTX GPU can load them, and pruning at this layer, before
# the COPY below, is what keeps their bytes out of the published image instead of
# merely deleting them in a later one.
# The compile is the single most expensive layer of this image and, unlike the
# checkout above, it does not consume the SGLang source: it consumes the patched
# FlashInfer sources, this toolchain, these flags and this ABI. The directory
# copied in below therefore carries fingerprint-keyed modules from one hosted
# runner to the next, and the step installs one of those instead of recompiling
# whenever every actual input is unchanged. An API-only release then restores the
# module in seconds; a changed kernel, compiler package, CUDA header, flag or
# resolved dependency misses the fingerprint and compiles, and an entry that is
# missing, foreign, malformed or short is reported and compiled rather than
# trusted. Nothing is keyed on the release revision, and nothing is pruned out of
# the checks below: --check still requires the packaged module. The workflow fills
# this directory from the flashinfer-sm120-cache tag of this image's registry, so a
# first build finds it empty and compiles; the modules inside are stored as .aot,
# not .so, because the repository .dockerignore keeps .so out of every context.
# The hosted build action exited 137 during this compile with four jobs.
# Serialize this memory-heavy extension on the small runner. Local builders
# can raise the build-only argument; the serving/JIT defaults stay unchanged.
COPY docker/pennyroyal/build-cache/ /tmp/penny-fi-cache/
ARG FLASHINFER_BUILD_JOBS=1
RUN MAX_JOBS="$FLASHINFER_BUILD_JOBS" FLASHINFER_NINJA_JOBS="$FLASHINFER_BUILD_JOBS" \
    FLASHINFER_WORKSPACE_BASE=/tmp/penny-fi-sm120 \
    PENNY_FLASHINFER_BUILD_CACHE=/tmp/penny-fi-cache \
    .venv/bin/python scripts/pennyroyal/flashinfer/install.py \
    && .venv/bin/python scripts/pennyroyal/flashinfer/install.py --check >/dev/null \
    && rm -rf /tmp/penny-fi-sm120
# The screened W4 verify pair is the second package-local native build: the two
# tested sources under python/sglang/srt/speculative/csrc compile here into
# compact_{air,chain}.so beside them, so serving only dlopens and never
# compiles. The step takes its headers from the FlashInfer above and honours
# this stage's CUDACXX/CUDA_HOME/CUDAHOSTCXX; both builds are export-checked
# before either installs, and --check requires both libraries and the exports
# the sampler binds (dynamic exports, not a freshness proof). A runtime opts in
# with SGLANG_PENNY_W4_SAMPLER_DIR=package; unset leaves the ordinary arm.
RUN .venv/bin/python scripts/pennyroyal/w4_sampler/install.py \
    && .venv/bin/python scripts/pennyroyal/w4_sampler/install.py --check >/dev/null
# NIXL POSIX and the optional NVMe PLE reader are built from pinned/vendored
# source. The reader installs outside the environment, so the gates that close
# this layer still see exactly the baseline, now including the two source-built
# NIXL wheels, and the freeze is the record of what this image installed.
RUN bash docker/pennyroyal/build-nixl.sh \
    && CARGO_TARGET_DIR=/tmp/penny-ple-cargo PYTHON=/opt/pennyroyal/.venv/bin/python \
      bash tools/ple_nvme/install.sh \
    && rm -rf /tmp/penny-ple-cargo \
    && .venv/bin/python scripts/pennyroyal/flashinfer/check_dependencies.py \
    && .venv/bin/python scripts/pennyroyal/dependency_parity.py check \
    && .venv/bin/python -m pip freeze > /opt/pennyroyal-container-packages.txt

# The reusable half of the build stage, and only that: the fingerprinted SM120
# modules the step above published and their records, under one directory so the
# hosted build can copy that subtree out of a created container instead of the
# whole rootfs. Publishing this target is how the compile survives a fresh hosted
# runner without exporting the wheels, the venv or any Ninja object. The stage has
# no command, because it is never run: `docker create` needs one supplied.
FROM scratch AS flashinfer-artifact
COPY --from=build /tmp/penny-fi-cache/ /cache/

FROM base AS runtime
ARG SOURCE_REVISION
# HiCache compiles its native SHA helper on first use and links libcrypto.
# Keeping only the shared library makes a fresh cache fail at its first insert.
RUN dnf install -y --setopt=install_weak_deps=False --nodocs openssl-devel \
    && dnf clean all
LABEL org.opencontainers.image.title="Pennyroyal SGLang for RTX PRO 6000" \
      org.opencontainers.image.source="https://github.com/jpezzulli/sglang-rtxpro6000" \
      org.opencontainers.image.revision="${SOURCE_REVISION}" \
      org.opencontainers.image.licenses="Apache-2.0"
COPY --from=build /opt/pennyroyal /opt/pennyroyal
# The venv is a symlink farm onto the uv-managed interpreter; it lives in the
# build stage because only uv there writes it, so the interpreter itself is the
# one runtime artifact copied out of that stage.
COPY --from=build /opt/python /opt/python
COPY --from=build /opt/pennyroyal-container-packages.txt /opt/pennyroyal-container-packages.txt
RUN install -m 0755 /opt/pennyroyal/docker/pennyroyal/entrypoint.sh /usr/local/bin/pennyroyal \
    && mkdir -p /cache /nixl \
    && chown penny:penny /cache /nixl
# No TILELANG_CACHE_DIR here on purpose (#65): the entry point and the startup
# scripts derive it under CACHE_BASE (default /cache), and a baked nonempty value
# would outrank an operator's own identical path. An arbitrary --user gets
# HOME=/, so nothing on the import path may depend on ~.
ENV CACHE_BASE=/cache NIXL_STORAGE_BASE=/nixl \
    HF_HOME=/cache/huggingface XDG_CACHE_HOME=/cache \
    SGLANG_MM_PREPROCESS_DEVICE=cpu \
    SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false
WORKDIR /opt/pennyroyal
USER penny
RUN PENNY_EXPECTED_SOURCE_REVISION="$SOURCE_REVISION" pennyroyal --check \
    && pennyroyal --help \
    && TORCH_EXTENSIONS_DIR=/tmp/penny-hicache-check .venv/bin/python -c \
      'from sglang.srt.mem_cache.cpp_utils.native_hash import get_native_hash; assert get_native_hash([1, 2, 3, 4], None, 4)' \
    && rm -rf /tmp/penny-hicache-check
EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=20m --retries=3 \
  CMD ["/opt/pennyroyal/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=3).close()"]
ENTRYPOINT ["/usr/local/bin/pennyroyal"]
CMD ["next"]
