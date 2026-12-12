#!/usr/bin/env bash
# Run the pinned RPM-domain estimator and its tests without importing the old simulator.
set -euo pipefail
cd "$(dirname "$0")/.."
revision=dcaa066f25f66d4fa97801e1c0b132db5556afab
mode=${1:-help}
case "$mode" in
  help|-h|--help)
    cat <<'HELP'
./gap identify check                       运行回归测试与合成数据拟合
./gap identify init                        生成测量模板，保留已有文件
./gap identify flight --negligible-drag    用机械 RPM 和质心 IMU 拟合
./gap identify rotor --negligible-drag     联合飞行和旋翼瞬态日志拟合
./gap identify static                      用台架数据单独交叉检验
./gap identify inertia --help              查看双线摆惯量计算参数

默认读写 outputs/measurements，可用 --directory outputs/目录 指定。
只处理离线文件。单位、测量假设和更换参数的步骤见 docs/identification.md。
HELP
    exit 0 ;;
  check|init|flight|rotor|static|inertia) ;;
  *) echo "未知命令，请查看 ./gap identify --help" >&2; exit 2 ;;
esac
shift
directory=outputs/measurements
args=()
while (($#)); do
  case "$1" in
    --directory) directory=${2:?缺少测量目录}; shift 2 ;;
    --directory=*) directory=${1#*=}; shift ;;
    --negligible-drag) args+=("$1"); shift ;;
    *)
      if [[ $mode != inertia ]]; then echo "未知选项 $1" >&2; exit 2; fi
      args+=("$1"); shift ;;
  esac
done
if [[ $mode == flight || $mode == rotor ]] && [[ ${args[0]:-} != --negligible-drag ]]; then
  echo "请先确认所选片段可忽略阻力及其他外力，再加 --negligible-drag" >&2
  exit 2
fi
directory=$(realpath -m -- "$directory")
if [[ $directory != "$PWD"/outputs/* ]]; then
  echo "测量目录必须位于本项目 outputs/ 内" >&2
  exit 2
fi
export GIT_NO_LAZY_FETCH=1
if ! git cat-file -e "$revision:crazyflow/identify_physics.py" 2>/dev/null; then
  echo "请在含 $revision 的完整 Git 克隆中运行，参见 docs/identification.md" >&2
  exit 1
fi
mkdir -p -- "$directory"
if [[ $mode == check ]]; then directory=$(mktemp -d "$directory/check-XXXXXXXX"); fi
echo "测量目录 $directory"

git archive "$revision" \
  crazyflow/identify_physics.py crazyflow/paths.py crazyflow/utils.py \
  crazyflow/drones/__init__.py crazyflow/dynamics/core.py crazyflow/control/transform.py \
  config/dynamics assets/drones/cf21B_500.xml tests/test_identify_physics.py |
docker run --rm --init -i --network=none --pull=never --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e JAX_PLATFORMS=cpu -e CRAZYFLOW_RESOURCE_ROOT=/tmp \
  -v "$directory:/data" -w /tmp --entrypoint bash "${GAP_IMAGE:-crazyflow:dani-zuanfeng}" -euc '
  tar -xf -
  # Import only the parameter loader. Use the Array API compatibility package in pinned SciPy.
  touch crazyflow/__init__.py
  echo "from .core import Dynamics, load_params" > crazyflow/dynamics/__init__.py
  echo "from scipy._external.array_api_compat import array_namespace, device" > array_api_compat.py
  # The archived static report contains np.int64 motor IDs, which json.dumps cannot serialize.
  sed -i "/motor_ids/s/[.]astype(int)/.astype(int).tolist()/" crazyflow/identify_physics.py
  identify() { python -m crazyflow.identify_physics "$@"; }
  mode=$1
  shift
  case "$mode" in
    inertia) identify inertia "$@" ;;
    init)
      identify template --output templates
      cp -n templates/measurements.toml /data/
      for name in flight rotor static; do
        for role in train valid; do
          cp -n "templates/$name.csv" "/data/${name}_$role.csv"
        done
      done ;;
    check|flight|rotor|static)
      fit=(export --measurements /data/measurements.toml)
      if [[ $mode == check ]]; then
        python -m pytest -q -p no:cacheprovider tests/test_identify_physics.py
        identify synthetic --output /data
        fit+=(--allow-synthetic)
        identify "${fit[@]}" --static /data/static_train.csv \
          --static-validation /data/static_valid.csv --output /data/static-check.toml
        fit+=(--negligible-drag)
      fi
      if [[ $mode == static ]]; then
        fit+=(--static /data/static_train.csv --static-validation /data/static_valid.csv)
        name=static-check
      else
        fit+=(--flight /data/flight_train.csv --flight-validation /data/flight_valid.csv)
        if [[ $mode == rotor || $mode == check ]]; then
          fit+=(--rotor /data/rotor_train.csv --rotor-validation /data/rotor_valid.csv)
        fi
        name=physical
      fi
      identify "${fit[@]}" "$@" --output "/data/$name.toml" ;;
  esac
' identify "$mode" "${args[@]}"
