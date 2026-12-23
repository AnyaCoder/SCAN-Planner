ARG BASE_IMAGE=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/library/ubuntu:20.04
FROM ${BASE_IMAGE}

ARG UBUNTU_MIRROR=http://mirrors.tuna.tsinghua.edu.cn/ubuntu
ARG ROS_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu
ARG ROS_FALLBACK_MIRROR=https://mirrors.cloud.tencent.com/ros2/ubuntu
ARG ROS_KEY_URL=https://mirrors.tuna.tsinghua.edu.cn/rosdistro/ros.key

ENV DEBIAN_FRONTEND=noninteractive

RUN sed -i \
      -e "s|http://archive.ubuntu.com/ubuntu/|${UBUNTU_MIRROR}/|g" \
      -e "s|http://security.ubuntu.com/ubuntu/|${UBUNTU_MIRROR}/|g" \
      /etc/apt/sources.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      gnupg2 \
      lsb-release \
    && rm -rf /var/lib/apt/lists/*

RUN install -d /usr/share/keyrings \
    && curl -fsSL "${ROS_KEY_URL}" \
      | gpg --dearmor -o /usr/share/keyrings/ros-archive-keyring.gpg

RUN set -eu; \
    probe="pool/main/r/ros-foxy-rclcpp/ros-foxy-rclcpp_2.4.3-1focal.20230527.051415_amd64.deb"; \
    if curl -fsI --max-time 15 "${ROS_MIRROR}/${probe}" >/dev/null; then \
      selected="${ROS_MIRROR}"; \
    else \
      selected="${ROS_FALLBACK_MIRROR}"; \
    fi; \
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] ${selected} focal main" \
      > /etc/apt/sources.list.d/ros2.list; \
    printf 'ROS 2 Foxy package source: %s\n' "${selected}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
      build-essential \
      cmake \
      git \
      ninja-build \
      pkg-config \
      python3-colcon-common-extensions \
      python3-setuptools \
      libeigen3-dev \
      libopencv-dev \
      libpcl-dev \
      ros-foxy-ament-index-cpp \
      ros-foxy-cv-bridge \
      ros-foxy-geometry-msgs \
      ros-foxy-message-filters \
      ros-foxy-nav-msgs \
      ros-foxy-pcl-conversions \
      ros-foxy-rmw-cyclonedds-cpp \
      ros-foxy-robot-state-publisher \
      ros-foxy-ros-base \
      ros-foxy-rosidl-default-generators \
      ros-foxy-rosidl-default-runtime \
      ros-foxy-sensor-msgs \
      ros-foxy-std-msgs \
      ros-foxy-tf2 \
      ros-foxy-tf2-geometry-msgs \
      ros-foxy-tf2-ros \
      ros-foxy-visualization-msgs \
    && rm -rf /var/lib/apt/lists/*

COPY entrypoint.sh /usr/local/bin/scan-sim-entrypoint
RUN chmod +x /usr/local/bin/scan-sim-entrypoint

ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ENV SCAN_BUILD_BASE=/opt/scan/build
ENV SCAN_INSTALL_BASE=/opt/scan/install

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/scan-sim-entrypoint"]
CMD ["sleep", "infinity"]
