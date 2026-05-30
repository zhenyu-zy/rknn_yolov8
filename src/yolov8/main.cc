// 基本头文件
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

// 多线程
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <atomic>

// 自定义头文件，定义YOLOv8模型相关函数与结构体
#include "yolov8.h"
#include "image_utils.h"
#include "file_utils.h"
#include "image_drawing.h"

// OpenCV头文件
#include <opencv2/opencv.hpp>

#include "ros/ros.h"
#include "std_msgs/String.h"
#include "geometry_msgs/Point.h"
#include <image_transport/image_transport.h>
#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/image_encodings.h>
#include <sensor_msgs/RegionOfInterest.h>

// ─── 线程安全队列（有界，满时丢弃旧帧）────────────────────────────────────────
template<typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(size_t max_size) : max_size_(max_size), stopped_(false) {}

    // 推入：满则丢弃最旧的帧
    void push(T item) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (q_.size() >= max_size_) {
            q_.pop();  // 丢弃旧帧，避免积压
        }
        q_.push(std::move(item));
        cv_.notify_one();
    }

    // 弹出：空则阻塞等待
    bool pop(T& item) {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this]{ return !q_.empty() || stopped_; });
        if (stopped_ && q_.empty()) return false;
        item = std::move(q_.front());
        q_.pop();
        return true;
    }

    void stop() {
        std::lock_guard<std::mutex> lock(mtx_);
        stopped_ = true;
        cv_.notify_all();
    }

private:
    std::queue<T> q_;
    std::mutex mtx_;
    std::condition_variable cv_;
    size_t max_size_;
    bool stopped_;
};

// ─── 推理结果结构体 ────────────────────────────────────────────────────────────
struct InferResult {
    cv::Mat frame;                    // 原始帧（用于绘制）
    object_detect_result_list results; // 检测结果
    float scale;
    int top, left;
    double elapsed_ms;                // 推理耗时
};

// 获取时间（微秒级）
double __get_us(struct timeval t) {
    return (t.tv_sec * 1000000 + t.tv_usec);
}

// Letterbox resize
cv::Mat letterbox_resize(const cv::Mat& src, int target_width, int target_height,
                          float& scale, int& top, int& left) {
    int original_width = src.cols;
    int original_height = src.rows;

    scale = std::min((float)target_width / original_width,
                     (float)target_height / original_height);
    int new_width  = int(original_width  * scale);
    int new_height = int(original_height * scale);

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(new_width, new_height));

    top          = (target_height - new_height) / 2;
    int bottom   = target_height - new_height - top;
    left         = (target_width  - new_width)  / 2;
    int right    = target_width  - new_width  - left;

    cv::Mat dst;
    cv::copyMakeBorder(resized, dst, top, bottom, left, right,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    return dst;
}

int main(int argc, char **argv) {
    ros::init(argc, argv, "yolov8_detection_node");
    ros::NodeHandle nh("~");

    // 话题发布者：检测到的目标类别、中心坐标、检测框、识别画面
    ros::Publisher pub_class  = nh.advertise<std_msgs::String>("/yolo/class", 10);
    ros::Publisher pub_center = nh.advertise<geometry_msgs::Point>("/yolo/center", 10);
    ros::Publisher pub_roi    = nh.advertise<sensor_msgs::RegionOfInterest>("/yolo/roi", 10);
    image_transport::ImageTransport it_pub(nh);
    image_transport::Publisher pub_image = it_pub.advertise("/yolo/image", 1);

    std::string model_path_str;
    if (!nh.getParam("model_path", model_path_str)) {
        ROS_ERROR("Parameter 'model_path' not set");
        return -1;
    }
    const char *model_path = model_path_str.c_str();

    // 从模型路径推导标签文件路径
    std::string model_dir = std::string(model_path).substr(0, std::string(model_path).find_last_of('/'));
    std::string label_path = model_dir + "/labels.txt";

    // 推理参数：从 ROS 参数读取，写入全局变量（在 init_post_process / yolov8.cc 中使用）
    extern int   g_obj_class_num;
    extern float g_nms_thresh;
    extern float g_box_thresh;
    nh.param("obj_class_num", g_obj_class_num, 80);
    nh.param("nms_thresh",    g_nms_thresh,    0.50f);
    nh.param("box_thresh",    g_box_thresh,    0.75f);
    ROS_INFO("obj_class_num=%d  nms_thresh=%.2f  box_thresh=%.2f",
             g_obj_class_num, g_nms_thresh, g_box_thresh);

    // 主实例（CORE_AUTO，用于 dup）
    rknn_app_context_t rknn_app_ctx;
    memset(&rknn_app_ctx, 0, sizeof(rknn_app_context_t));

    init_post_process(label_path.c_str());

    int ret = init_yolov8_model(model_path, &rknn_app_ctx);
    if (ret != 0) {
        printf("init_yolov8_model fail! ret=%d\n", ret);
        return -1;
    }

    // 推理线程数：从 ROS 参数读取，默认3（对应3个NPU核心）
    int NUM_INFER = 3;
    nh.param("num_infer", NUM_INFER, 3);
    if (NUM_INFER < 1) NUM_INFER = 1;
    if (NUM_INFER > 6) NUM_INFER = 6;
    ROS_INFO("num_infer = %d", NUM_INFER);

    // 前3个线程分别绑定 CORE_0/1/2，超出部分使用 CORE_AUTO
    const rknn_core_mask base_masks[3] = {
        RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2
    };
    std::vector<rknn_core_mask> core_masks(NUM_INFER);
    for (int i = 0; i < NUM_INFER; i++)
        core_masks[i] = (i < 3) ? base_masks[i] : RKNN_NPU_CORE_AUTO;

    std::vector<rknn_app_context_t> infer_ctx(NUM_INFER);
    for (int i = 0; i < NUM_INFER; i++) {
        memset(&infer_ctx[i], 0, sizeof(rknn_app_context_t));
        if (dup_yolov8_model(&rknn_app_ctx, &infer_ctx[i], core_masks[i]) != 0) {
            printf("dup_yolov8_model[%d] fail!\n", i);
            return -1;
        }
        printf("NPU instance %d bound to core %d\n", i, i);
    }

    const int input_width  = 640;
    const int input_height = 640;

    int queue_size = 6;
    nh.param("queue_size", queue_size, 6);
    if (queue_size < 1) queue_size = 1;
    BoundedQueue<cv::Mat>     frame_queue(queue_size);
    BoundedQueue<InferResult> result_queue(queue_size);
    std::atomic<bool> running{true};

    // ── 订阅 /usb_cam/image_raw，回调中将帧推入队列 ──────────────────────────
    image_transport::ImageTransport it_sub(nh);
    image_transport::Subscriber sub_image = it_sub.subscribe(
        "/camera/color/image_raw", 1,
        [&](const sensor_msgs::ImageConstPtr& msg) {
            if (!running) return;
            cv_bridge::CvImageConstPtr cv_ptr;
            try {
                cv_ptr = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::BGR8);
            } catch (cv_bridge::Exception& e) {
                ROS_ERROR("cv_bridge exception: %s", e.what());
                return;
            }
            frame_queue.push(cv_ptr->image.clone());
        });

    // ── Threads 2~4：3个NPU推理线程，各绑定一个核心 ─────────────────────────
    auto infer_func = [&](int idx) {
        rknn_app_context_t* ctx = &infer_ctx[idx];
        while (running) {
            cv::Mat frame;
            if (!frame_queue.pop(frame)) break;

            struct timeval t0, t1;
            gettimeofday(&t0, NULL);

            cv::Mat rgb_image;
            cv::cvtColor(frame, rgb_image, cv::COLOR_BGR2RGB);

            float scale; int top, left;
            cv::Mat input_image = letterbox_resize(rgb_image, input_width, input_height,
                                                   scale, top, left);

            image_buffer_t src_image;
            src_image.width     = input_width;
            src_image.height    = input_height;
            src_image.format    = IMAGE_FORMAT_RGB888;
            src_image.virt_addr = (unsigned char *)input_image.data;

            InferResult ir;
            ir.frame = std::move(frame);
            ir.scale = scale;
            ir.top   = top;
            ir.left  = left;

            int r = inference_yolov8_model(ctx, &src_image, &ir.results);

            gettimeofday(&t1, NULL);
            ir.elapsed_ms = (__get_us(t1) - __get_us(t0)) / 1000.0;

            if (r == 0) result_queue.push(std::move(ir));
        }
    };

    std::vector<std::thread> infer_threads(NUM_INFER);
    std::atomic<int> infer_done{0};
    for (int i = 0; i < NUM_INFER; i++) {
        infer_threads[i] = std::thread([&, i]() {
            infer_func(i);
            // 最后一个推理线程退出时关闭 result_queue
            if (++infer_done == NUM_INFER)
                result_queue.stop();
        });
    }

    // ── 使用 AsyncSpinner 在后台线程处理 ROS 回调（含图像订阅）────────────────
    ros::AsyncSpinner spinner(2);
    spinner.start();

    // ── 主线程：绘制 + 显示 + ROS 发布 ──────────────────────────────────────
    struct timeval disp_t0, disp_t1;
    bool first_frame = true;

    while (ros::ok() && running) {
        InferResult ir;
        if (!result_queue.pop(ir)) break;

        if (first_frame) {
            gettimeofday(&disp_t0, NULL);
            first_frame = false;
        }

        cv::Mat& frame = ir.frame;

        for (int i = 0; i < ir.results.count; i++) {
            object_detect_result *det = &ir.results.results[i];

            int x1 = std::max(0, std::min((int)((det->box.left   - ir.left) / ir.scale), frame.cols-1));
            int y1 = std::max(0, std::min((int)((det->box.top    - ir.top)  / ir.scale), frame.rows-1));
            int x2 = std::max(0, std::min((int)((det->box.right  - ir.left) / ir.scale), frame.cols-1));
            int y2 = std::max(0, std::min((int)((det->box.bottom - ir.top)  / ir.scale), frame.rows-1));

            const char* label = coco_cls_to_name(det->cls_id);
            int cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;

            printf("Detected: %s at (%d,%d) conf=%.1f%%\n", label, cx, cy, det->prop*100);

            std_msgs::String class_msg;
            class_msg.data = std::string(label);
            pub_class.publish(class_msg);

            geometry_msgs::Point center_msg;
            center_msg.x = cx;
            center_msg.y = cy;
            center_msg.z = det->cls_id;
            pub_center.publish(center_msg);

            sensor_msgs::RegionOfInterest roi_msg;
            roi_msg.x_offset = x1;
            roi_msg.y_offset = y1;
            roi_msg.width    = x2 - x1;
            roi_msg.height   = y2 - y1;
            pub_roi.publish(roi_msg);

            cv::rectangle(frame, cv::Point(x1,y1), cv::Point(x2,y2), cv::Scalar(0,255,0), 2);
            cv::circle(frame, cv::Point(cx,cy), 4, cv::Scalar(255,0,0), -1);

            char buf[128];
            snprintf(buf, sizeof(buf), "%s %.1f%%", label, det->prop*100);
            cv::putText(frame, buf, cv::Point(x1, y1-5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0,0,255), 1);
            snprintf(buf, sizeof(buf), "%s (%d,%d)", label, cx, cy);
            cv::putText(frame, buf, cv::Point(cx+5, cy-5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255,255,0), 1);
        }

        // FPS（基于显示帧率）
        gettimeofday(&disp_t1, NULL);
        float fps = 1000.0f / ((__get_us(disp_t1) - __get_us(disp_t0)) / 1000.0f);
        gettimeofday(&disp_t0, NULL);

        cv::putText(frame, cv::format("FPS:%.1f  Infer:%.1fms", fps, ir.elapsed_ms),
                    cv::Point(10,25), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255,0,0), 2);

        // 发布带检测框的画面到 ROS 话题
        sensor_msgs::ImagePtr img_msg = cv_bridge::CvImage(
            std_msgs::Header(), "bgr8", frame).toImageMsg();
        img_msg->header.stamp = ros::Time::now();
        pub_image.publish(img_msg);

        // cv::imshow("YOLOv8 Detection", frame);
        // char key = cv::waitKey(1);
        // if (key == 27 || key == 'q') {
        //     running = false;
        //     break;
        // }
    }

    running = false;
    frame_queue.stop();
    result_queue.stop();

    for (int i = 0; i < NUM_INFER; i++)
        infer_threads[i].join();

    spinner.stop();
    cv::destroyAllWindows();
    deinit_post_process();
    for (int i = 0; i < NUM_INFER; i++)
        release_yolov8_model(&infer_ctx[i]);
    release_yolov8_model(&rknn_app_ctx);
    return 0;
}
