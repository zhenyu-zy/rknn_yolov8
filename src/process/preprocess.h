#ifndef _RKNN_DEMO_YOLOV8_H_
#define _RKNN_DEMO_YOLOV8_H_

#include <stdio.h>
#include "im2d.h"
#include "rga.h"
#include "opencv2/core/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"
#include "postprocess.h"

cv::Mat letterbox_resize(const cv::Mat& src, int target_width, int target_height, float& scale, int& top, int& left);

#endif //_RKNN_YOLOV8_DEMO_PREPROCESS_H_
