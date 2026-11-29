# Build and run image for the enclave and the checkers: Ubuntu 24.04, Intel SGX SDK 2.29, the SGX runtime, Python 3 with numpy.
FROM ubuntu:24.04
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
      build-essential git wget curl ca-certificates gnupg pkg-config libssl-dev libcurl4-openssl-dev \
      libprotobuf-dev protobuf-compiler python3 python3-pip python3-numpy \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://download.01.org/intel-sgx/sgx_repo/ubuntu/intel-sgx-deb.key \
      | gpg --dearmor > /usr/share/keyrings/intel-sgx-archive-keyring.gpg && \
    echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-sgx-archive-keyring.gpg] https://download.01.org/intel-sgx/sgx_repo/ubuntu noble main" \
      > /etc/apt/sources.list.d/intel-sgx.list
RUN apt-get update && apt-get install -y \
      libsgx-launch libsgx-urts libsgx-uae-service libsgx-quote-ex libsgx-epid libsgx-ae-epid libsgx-ae-le \
      sgx-aesm-service libsgx-aesm-launch-plugin libsgx-aesm-epid-plugin libsgx-aesm-quote-ex-plugin \
    && rm -rf /var/lib/apt/lists/*
RUN cd /tmp && wget -q https://download.01.org/intel-sgx/sgx-linux/2.29/distro/ubuntu24.04-server/sgx_linux_x64_sdk_2.29.100.1.bin && \
    chmod +x sgx_linux_x64_sdk_2.29.100.1.bin && echo -e "no\n/opt/intel" | ./sgx_linux_x64_sdk_2.29.100.1.bin && \
    rm sgx_linux_x64_sdk_2.29.100.1.bin
RUN echo 'source /opt/intel/sgxsdk/environment' >> /etc/bash.bashrc
WORKDIR /workspace
CMD ["/bin/bash"]
