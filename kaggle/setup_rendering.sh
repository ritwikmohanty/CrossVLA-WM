#!/usr/bin/env bash
# Headless MuJoCo rendering on Kaggle. Installs the GPU (EGL) and CPU (OSMesa) backends, then test-renders
# with each in a separate process and prints which work. Use the first that works:
#   %env MUJOCO_GL=<backend>   and   %env PYOPENGL_PLATFORM=<backend>
set -u

apt-get -qq update >/dev/null
DEBIAN_FRONTEND=noninteractive apt-get -qq install -y libglvnd0 libegl1 libgl1 libosmesa6 >/dev/null

# Kaggle mounts the NVIDIA driver but often not its EGL vendor file, so libglvnd cannot find the GPU.
vendor=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
if ldconfig -p | grep -q libEGL_nvidia.so.0 && [ ! -e "$vendor" ]; then
  mkdir -p "$(dirname "$vendor")"
  echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}' > "$vendor"
fi
echo "nvidia EGL library: $(ldconfig -p | grep -c libEGL_nvidia.so.0) found; vendor file: $(ls "$vendor" 2>/dev/null || echo none)"

render='import mujoco; m = mujoco.MjModel.from_xml_string("<mujoco/>"); r = mujoco.Renderer(m, 64, 64); r.update_scene(mujoco.MjData(m)); print(r.render().shape)'
for gl in egl osmesa; do
  if MUJOCO_GL=$gl PYOPENGL_PLATFORM=$gl timeout 120 python -c "$render" >/dev/null 2>&1; then
    echo "$gl: works"
  else
    echo "$gl: fails"
  fi
done
