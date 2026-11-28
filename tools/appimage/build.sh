#!/bin/sh
# Builds dist/HouseOfTheDead3-recomp-x86_64.AppImage inside the Ubuntu 22.04 container
# (tools/appimage/Dockerfile). Needs docker and the generated code (generated/).
set -e
root=$(cd "$(dirname "$0")/../.." && pwd)
# Known shaders from the local cache (work/shadercache), built at startup by fresh installs.
python3 "$root/tools/make_shader_seed.py" || echo "warning: no shader seed (fresh installs compile shaders while playing)"
docker build -t hotd3-appimage "$root/tools/appimage"
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$root:/src" -w /src hotd3-appimage sh -c '
  set -e
  cmake -S . -B build-appimage -G Ninja -DCMAKE_BUILD_TYPE=Release -DHOTD3_NATIVE=OFF -DHOTD3_STATIC_SHADERC=ON \
        -DVulkan_INCLUDE_DIR=/src/work/third_party/Vulkan-Headers/include
  cmake --build build-appimage --target hotd3
  rm -rf build-appimage/AppDir
  linuxdeploy --appdir build-appimage/AppDir -e build-appimage/runtime/hotd3 \
      -d tools/appimage/hotd3-recomp.desktop -i tools/appimage/hotd3-recomp.png --output appimage
  mkdir -p dist && mv -f *House_of_the_Dead_III*-x86_64.AppImage dist/HouseOfTheDead3-recomp-x86_64.AppImage
'
echo "built $root/dist/HouseOfTheDead3-recomp-x86_64.AppImage"
