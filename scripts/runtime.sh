#!/bin/bash
source scripts/kit.sh
case "$command_name" in
  setup)
    kit_image
    cf_runtime setup
    docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/outputs:/outputs" "$CF_IMAGE" \
      python -c 'import imageio_ffmpeg, shutil; shutil.copy(imageio_ffmpeg.get_ffmpeg_exe(),"/outputs/ffmpeg")'
    ;;
  compare) exec scripts/compare.sh ;;
  train) cf_runtime; cf_container python -m experiment.train "$@" ;;
  smoke|original|evaluate|gui|movie|benchmark|camera|native)
    kit_image
    kit_opts+=(-e CF_BANDWIDTH -e CF_MOVIE_WIND)
    kit_run "$command_name" "${CF_GAIN:-/work/release/selected.npz}" "$@" ;;
  *) cat <<'HELP'
./dani setup                  下载固定版本 Isaac Sim 6.0.1、原项目和训练依赖
./dani smoke                  上游夹具掉落测试
./dani camera                 上游相机测试
./dani original               上游完整任务
./dani evaluate               使用训练好的增益网络
./dani benchmark              飞行复测，参数见实验手册
./dani compare                重跑两档阵风的全套触地试验
./dani gui                    使用 Isaac Sim 窗口
./dani movie                  调用上游 RTX 录制
./dani native 文件名 [选项]    运行上游 scripts 中的脚本
./dani train [选项]           训练视觉融合器
./dani test                   离线测试
./dani identify --help        独立 Crazyflie 参数辨识
HELP
  ;;
esac
