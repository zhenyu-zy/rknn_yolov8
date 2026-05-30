# QRCodeResult.msg
# 单帧图像中所有二维码的识别结果

std_msgs/Header header       # 时间戳与坐标系

int32   count                # 本帧识别到的二维码数量

string[] data                # 每个二维码解析出的文本内容
                             # 长度 = count

float32[] corners            # 所有二维码的角点坐标（图像像素坐标）
                             # 每个二维码占 8 个值：x0,y0, x1,y1, x2,y2, x3,y3
                             # 顺序：左上→右上→右下→左下
                             # 总长度 = count * 8
