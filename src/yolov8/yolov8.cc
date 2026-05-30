#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "yolov8.h"
#include "common.h"
#include "file_utils.h"
#include "image_utils.h"

// 运行时阈值，由 main.cc 通过 extern 设置
float g_nms_thresh = 0.50f;
float g_box_thresh = 0.75f;

/**
 * 打印张量属性信息，用于调试
 * @param attr 张量属性结构体指针
 */
static void dump_tensor_attr(rknn_tensor_attr *attr)
{
    printf("  index=%d, name=%s, n_dims=%d, dims=[%d, %d, %d, %d], n_elems=%d, size=%d, fmt=%s, type=%s, qnt_type=%s, "
           "zp=%d, scale=%f\n",
           attr->index, attr->name, attr->n_dims, attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
           attr->n_elems, attr->size, get_format_string(attr->fmt), get_type_string(attr->type),
           get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}

/**
 * 初始化YOLOv8模型
 * @param model_path RKNN模型文件路径
 * @param app_ctx 应用上下文结构体指针，存储模型运行时信息
 * @return 成功返回0，失败返回-1
 */
int init_yolov8_model(const char *model_path, rknn_app_context_t *app_ctx)
{
    int ret;
    int model_len = 0;
    char *model;
    rknn_context ctx = 0;

    // 从文件加载RKNN模型数据
    model_len = read_data_from_file(model_path, &model);
    if (model == NULL)
    {
        printf("load_model fail!\n");
        return -1;
    }

    // 初始化RKNN上下文
    ret = rknn_init(&ctx, model, model_len, 0, NULL);
    free(model);  // 模型加载后释放内存
    if (ret < 0)
    {
        printf("rknn_init fail! ret=%d\n", ret);
        return -1;
    }

    // 默认 AUTO，多实例时由 dup_yolov8_model 指定核心
    ret = rknn_set_core_mask(ctx, RKNN_NPU_CORE_AUTO);
    if (ret < 0)
    {
        printf("rknn_set_core_mask fail! ret=%d\n", ret);
    }

    // 查询模型输入输出数量
    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC)
    {
        printf("rknn_query fail! ret=%d\n", ret);
        return -1;
    }
    printf("model input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);

    // 查询模型输入张量信息
    printf("input tensors:\n");
    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, sizeof(input_attrs));
    for (int i = 0; i < io_num.n_input; i++)
    {
        input_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&(input_attrs[i]));  // 打印输入张量属性
    }

    // 查询模型输出张量信息
    printf("output tensors:\n");
    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, sizeof(output_attrs));
    for (int i = 0; i < io_num.n_output; i++)
    {
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC)
        {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        dump_tensor_attr(&(output_attrs[i]));  // 打印输出张量属性
    }

    // 保存上下文和模型信息到应用上下文
    app_ctx->rknn_ctx = ctx;

    // 判断模型是否为量化模型
    if (output_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && output_attrs[0].type == RKNN_TENSOR_INT8)
    {
        app_ctx->is_quant = true;
    }
    else
    {
        app_ctx->is_quant = false;
    }

    // 保存输入输出信息和模型尺寸
    app_ctx->io_num = io_num;
    app_ctx->input_attrs = (rknn_tensor_attr *)malloc(io_num.n_input * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->input_attrs, input_attrs, io_num.n_input * sizeof(rknn_tensor_attr));
    app_ctx->output_attrs = (rknn_tensor_attr *)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    memcpy(app_ctx->output_attrs, output_attrs, io_num.n_output * sizeof(rknn_tensor_attr));

    // 获取模型输入尺寸，支持NCHW和NHWC格式
    if (input_attrs[0].fmt == RKNN_TENSOR_NCHW)
    {
        printf("model is NCHW input fmt\n");
        app_ctx->model_channel = input_attrs[0].dims[1];
        app_ctx->model_height = input_attrs[0].dims[2];
        app_ctx->model_width = input_attrs[0].dims[3];
    }
    else
    {
        printf("model is NHWC input fmt\n");
        app_ctx->model_height = input_attrs[0].dims[1];
        app_ctx->model_width = input_attrs[0].dims[2];
        app_ctx->model_channel = input_attrs[0].dims[3];
    }
    printf("model input height=%d, width=%d, channel=%d\n",
           app_ctx->model_height, app_ctx->model_width, app_ctx->model_channel);

    return 0;
}

/**
 * 释放YOLOv8模型资源
 * @param app_ctx 应用上下文结构体指针
 * @return 成功返回0
 */
int release_yolov8_model(rknn_app_context_t *app_ctx)
{
    // 释放输入输出属性内存
    if (app_ctx->input_attrs != NULL)
    {
        free(app_ctx->input_attrs);
        app_ctx->input_attrs = NULL;
    }
    if (app_ctx->output_attrs != NULL)
    {
        free(app_ctx->output_attrs);
        app_ctx->output_attrs = NULL;
    }
    // 销毁RKNN上下文
    if (app_ctx->rknn_ctx != 0)
    {
        rknn_destroy(app_ctx->rknn_ctx);
        app_ctx->rknn_ctx = 0;
    }
    return 0;
}

/**
 * 运行YOLOv8模型推理
 * @param app_ctx 应用上下文结构体指针
 * @param img 输入图像缓冲区
 * @param od_results 输出的目标检测结果列表
 * @return 成功返回0，失败返回错误码
 */
int inference_yolov8_model(rknn_app_context_t *app_ctx, image_buffer_t *img, object_detect_result_list *od_results)
{
    int ret;
    image_buffer_t dst_img;  // 目标图像（模型输入）
    letterbox_t letter_box;  // 图像填充信息
    rknn_input inputs[app_ctx->io_num.n_input];  // 模型输入
    rknn_output outputs[app_ctx->io_num.n_output];  // 模型输出
    const float nms_threshold      = g_nms_thresh;
    const float box_conf_threshold = g_box_thresh;
    int bg_color = 114;  // 填充背景色（灰色）

    // 参数检查
    if ((!app_ctx) || !(img) || (!od_results))
    {
        return -1;
    }

    // 初始化数据结构
    memset(od_results, 0x00, sizeof(*od_results));
    memset(&letter_box, 0, sizeof(letterbox_t));
    memset(&dst_img, 0, sizeof(image_buffer_t));
    memset(inputs, 0, sizeof(inputs));
    memset(outputs, 0, sizeof(outputs));

    // 图像预处理准备
    dst_img.width = app_ctx->model_width;
    dst_img.height = app_ctx->model_height;
    dst_img.format = IMAGE_FORMAT_RGB888;
    dst_img.size = get_image_size(&dst_img);
    dst_img.virt_addr = (unsigned char *)malloc(dst_img.size);
    if (dst_img.virt_addr == NULL)
    {
        printf("malloc buffer size:%d fail!\n", dst_img.size);
        return -1;
    }

    // 使用letterbox方法调整图像大小，保持宽高比并填充边界
    ret = convert_image_with_letterbox(img, &dst_img, &letter_box, bg_color);
    if (ret < 0)
    {
        printf("convert_image_with_letterbox fail! ret=%d\n", ret);
        return -1;
    }

    // 设置模型输入
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].size = app_ctx->model_width * app_ctx->model_height * app_ctx->model_channel;
    inputs[0].buf = dst_img.virt_addr;

    // 设置模型输入数据
    ret = rknn_inputs_set(app_ctx->rknn_ctx, app_ctx->io_num.n_input, inputs);
    if (ret < 0)
    {
        printf("rknn_input_set fail! ret=%d\n", ret);
        return -1;
    }

    // 执行模型推理
    //printf("rknn_run\n");
    ret = rknn_run(app_ctx->rknn_ctx, nullptr);
    if (ret < 0)
    {
        printf("rknn_run fail! ret=%d\n", ret);
        return -1;
    }

    // 获取模型输出
    memset(outputs, 0, sizeof(outputs));
    for (int i = 0; i < app_ctx->io_num.n_output; i++)
    {
        outputs[i].index = i;
        outputs[i].want_float = (!app_ctx->is_quant);  // 是否需要浮点输出
    }
    ret = rknn_outputs_get(app_ctx->rknn_ctx, app_ctx->io_num.n_output, outputs, NULL);
    if (ret < 0)
    {
        printf("rknn_outputs_get fail! ret=%d\n", ret);
        goto out;  // 跳转到清理代码
    }

    // 后处理：解析模型输出，应用置信度过滤和NMS
    post_process(app_ctx, outputs, &letter_box, box_conf_threshold, nms_threshold, od_results);

    // 释放模型输出资源
    rknn_outputs_release(app_ctx->rknn_ctx, app_ctx->io_num.n_output, outputs);

out:
    // 释放预处理图像内存
    if (dst_img.virt_addr != NULL)
    {
        free(dst_img.virt_addr);
    }

    return ret;
}

/**
 * 从已有上下文复制出新实例，绑定指定NPU核心（用于多实例并行推理）
 * @param src_ctx 源上下文（由 init_yolov8_model 初始化）
 * @param dst_ctx 目标上下文
 * @param core    绑定的NPU核心，如 RKNN_NPU_CORE_0/1/2
 */
int dup_yolov8_model(rknn_app_context_t *src_ctx, rknn_app_context_t *dst_ctx, rknn_core_mask core)
{
    int ret;
    rknn_context dup_ctx = 0;

    ret = rknn_dup_context(&src_ctx->rknn_ctx, &dup_ctx);
    if (ret < 0)
    {
        printf("rknn_dup_context fail! ret=%d\n", ret);
        return -1;
    }

    ret = rknn_set_core_mask(dup_ctx, core);
    if (ret < 0)
    {
        printf("rknn_set_core_mask fail! ret=%d\n", ret);
        rknn_destroy(dup_ctx);
        return -1;
    }

    // 复制上下文元数据
    dst_ctx->rknn_ctx     = dup_ctx;
    dst_ctx->io_num       = src_ctx->io_num;
    dst_ctx->model_width  = src_ctx->model_width;
    dst_ctx->model_height = src_ctx->model_height;
    dst_ctx->model_channel= src_ctx->model_channel;
    dst_ctx->is_quant     = src_ctx->is_quant;

    dst_ctx->input_attrs  = (rknn_tensor_attr *)malloc(src_ctx->io_num.n_input  * sizeof(rknn_tensor_attr));
    dst_ctx->output_attrs = (rknn_tensor_attr *)malloc(src_ctx->io_num.n_output * sizeof(rknn_tensor_attr));
    memcpy(dst_ctx->input_attrs,  src_ctx->input_attrs,  src_ctx->io_num.n_input  * sizeof(rknn_tensor_attr));
    memcpy(dst_ctx->output_attrs, src_ctx->output_attrs, src_ctx->io_num.n_output * sizeof(rknn_tensor_attr));

    return 0;
}
