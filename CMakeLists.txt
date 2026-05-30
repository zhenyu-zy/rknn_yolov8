cmake_minimum_required(VERSION 3.10)
project(rknn_yolov8)

set(TARGET_LIB_ARCH aarch64)

set(SRC_DIR        ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(THIRD_PARTY_DIR ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty)

# rknn runtime
set(RKNN_PATH        ${THIRD_PARTY_DIR}/rknpu2)
set(LIBRKNNRT        ${RKNN_PATH}/Linux/${TARGET_LIB_ARCH}/librknnrt.so)
set(LIBRKNNRT_INCLUDES ${RKNN_PATH}/include)

# rga
set(RGA_PATH     ${THIRD_PARTY_DIR}/librga)
set(LIBRGA       ${RGA_PATH}/Linux/${TARGET_LIB_ARCH}/librga.a)
set(LIBRGA_SO    ${RGA_PATH}/Linux/${TARGET_LIB_ARCH}/librga.so)
set(LIBRGA_INCLUDES ${RGA_PATH}/include)

# jpeg turbo
set(JPEG_PATH    ${THIRD_PARTY_DIR}/jpeg_turbo)
set(LIBJPEG      ${JPEG_PATH}/Linux/${TARGET_LIB_ARCH}/libturbojpeg.a)
set(LIBJPEG_INCLUDES ${JPEG_PATH}/include)

# stb
set(STB_INCLUDES ${THIRD_PARTY_DIR}/stb_image)

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

find_package(catkin REQUIRED COMPONENTS
    roscpp
    std_msgs
    geometry_msgs
    sensor_msgs
    cv_bridge
    image_transport
    message_generation
)

## 声明自定义消息
add_message_files(
  FILES
  QRCodeResult.msg
)

## 生成消息（依赖 std_msgs）
generate_messages(
  DEPENDENCIES
  std_msgs
)

catkin_package()

# ---------- static utility libraries ----------

add_definitions(-DLIBRGA_IM2D_HANDLE)

add_library(fileutils STATIC ${SRC_DIR}/common/file_utils.c)
target_include_directories(fileutils PUBLIC ${SRC_DIR}/common)

add_library(imagedrawing STATIC ${SRC_DIR}/image/image_drawing.c)
target_include_directories(imagedrawing PUBLIC
    ${SRC_DIR}/image
    ${SRC_DIR}/common
)

add_library(imageutils STATIC ${SRC_DIR}/image/image_utils.c)
target_include_directories(imageutils PUBLIC
    ${SRC_DIR}/image
    ${SRC_DIR}/common
    ${STB_INCLUDES}
    ${LIBRGA_INCLUDES}
    ${LIBJPEG_INCLUDES}
)
target_link_libraries(imageutils ${LIBRGA} ${LIBJPEG})

# ---------- main executable ----------

add_executable(rknn_yolov8_ros
    ${SRC_DIR}/yolov8/main.cc
    ${SRC_DIR}/yolov8/yolov8.cc
    ${SRC_DIR}/process/postprocess.cc
)

target_include_directories(rknn_yolov8_ros PRIVATE
    ${SRC_DIR}/yolov8
    ${SRC_DIR}/process
    ${SRC_DIR}/image
    ${SRC_DIR}/common
    ${LIBRKNNRT_INCLUDES}
    ${catkin_INCLUDE_DIRS}
)

target_link_libraries(rknn_yolov8_ros
    imageutils
    fileutils
    imagedrawing
    ${OpenCV_LIBS}
    ${LIBRKNNRT}
    ${catkin_LIBRARIES}
    Threads::Threads
    dl
)

# ---------- install ----------

catkin_install_python(PROGRAMS
    scripts/kcf_follow.py
    scripts/imageResize.py
    scripts/qr_detector_node.py
    scripts/2d_kcf_follow.py
    DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(TARGETS rknn_yolov8_ros
    RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/weights/
    DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/weights
    FILES_MATCHING PATTERN "*.rknn" PATTERN "*.txt"
)

install(FILES
    ${LIBRKNNRT}
    ${LIBRGA_SO}
    DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
)

install(DIRECTORY launch/
    DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)
