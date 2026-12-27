#!/bin/bash
source scripts/kit.sh
case "$command_name" in
  setup) kit_image; kit_run python -c 'import skrl,torch;print(skrl.__version__,skrl.__file__,torch.version.cuda)' ;;
  train|original|gui|movie|evaluate|isaac|search|export)
    kit_image
    kit_opts+=(-e CF_GENERATIONS -e CF_POPULATION -e CF_FOCUS -e CF_PROBE -e CF_OUTPUT -e CF_HORIZON -e CF_MASS)
    kit_run "${command_name/isaac/python}" "$@" ;;
  *) cat <<'HELP'
./dani setup                    准备 Isaac Lab 3.0 beta2 和原项目
./dani original                 原版 4096 环境 MAPPO
./dani train [选项]             转发上游训练参数
./dani search                   在原版环境搜索分布式反馈参数
./dani export SRC DST           提取推理权重
./dani evaluate --checkpoint PATH  运行 20 秒评测
./dani replay TRIALS [选项]     按实测姿态回放
./dani gui --checkpoint PATH    原生 Isaac Lab 界面
./dani movie --checkpoint PATH  原生录制
./dani isaac [选项]             在 Isaac Python 内执行
./dani identify --help          独立 Crazyflie 参数辨识
HELP
   ;;
esac
