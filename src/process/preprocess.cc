// 基本头文件
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

// 自定义头文件，定义YOLOv8模型相关函数与结构体
#include "yolov8.h"
#include "image_utils.h"
#include "file_utils.h"
#include "image_drawing.h"

// OpenCV头文件
#include <opencv2/opencv.hpp>


// Letterbox resize：将图像按比例缩放到目标尺寸（保持宽高比），并使用灰色填充边框
cv::Mat letterbox_resize(const cv::Mat& src, int target_width, int target_height, float& scale, int& top, int& left) {
    int original_width = src.cols;
    int original_height = src.rows;

    // 计算缩放比例
    scale = std::min((float)target_width / original_width, (float)target_height / original_height);
    int new_width = int(original_width * scale);
    int new_height = int(original_height * scale);

    // 缩放图像
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(new_width, new_height));

    // 计算填充边界
    top = (target_height - new_height) / 2;
    int bottom = target_height - new_height - top;
    left = (target_width - new_width) / 2;
    int right = target_width - new_width - left;

    // 添加灰色边框，返回处理后的图像
    cv::Mat dst;
    cv::copyMakeBorder(resized, dst, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    return dst;
}
