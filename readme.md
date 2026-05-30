./build-linux.sh -t rk3588 -a aarch64 -d yolov8
./rknn_yolov8_ros model/yolov8.rknn
watch sudo cat /sys/kernel/debug/rknpu/load
