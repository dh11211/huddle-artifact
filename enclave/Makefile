# Enclave and host application. Usage: make all NAME=<build name> ABL="<flags>"  (scripts/build.sh passes the flags of each build)
SGX_SDK ?= /opt/intel/sgxsdk
SGX_MODE ?= HW
SGX_ARCH ?= x64
SGX_DEBUG ?= 0
SGX_PRERELEASE ?= 1
NAME ?= ed
ABL ?=
BENCH_CFG ?= Enclave/Enclave.config.xml
N_PROFILE ?= n_profile_1180k_balanced
N_PROFILE_DEFINES := $(shell python3 -c "import json; d=json.load(open('configs/$(N_PROFILE).json')); print(' '.join(f'-D{k}={v}' for k,v in d.items()))")
HD_COMMON_CFLAGS := $(N_PROFILE_DEFINES) -DHD_L=25 -DHD_PROBE_EXTRACT_CAP=1024 -DHD_AVX2_CMOV=1 -mavx2 -DHD_SKIP_VH_TEST -DHD_RETURN_PAYLOAD=1
EXTRA_CFLAGS := -DHD_MEASUREMENT_ONLY -DHD_EVICT_RATE=1 -DHD_BG_EVICT_BATCH=0u

include $(SGX_SDK)/buildenv.mk

SGX_COMMON_FLAGS := -m64 -O2
SGX_LIBRARY_PATH := $(SGX_SDK)/lib64
SGX_ENCLAVE_SIGNER := $(SGX_SDK)/bin/x64/sgx_sign
SGX_EDGER8R := $(SGX_SDK)/bin/x64/sgx_edger8r
SGX_COMMON_FLAGS += -Wall -Wextra -Wpointer-arith -Wreturn-type \
				-Waddress -Wformat-security -Wfloat-equal \
				-Wundef -Wshadow -Wcast-align -Wredundant-decls
SGX_COMMON_CFLAGS := $(SGX_COMMON_FLAGS) -Wjump-misses-init -Wstrict-prototypes
SGX_COMMON_CXXFLAGS := $(SGX_COMMON_FLAGS) -std=c++17

OUT := build/$(NAME)
App_C_Flags := -fPIC -Wno-attributes -IInclude -IApp -I$(SGX_SDK)/include -DNDEBUG -UEDEBUG -UDEBUG $(HD_COMMON_CFLAGS) $(ABL)
App_Link_Flags := -L$(SGX_LIBRARY_PATH) -lsgx_urts -lpthread

Enclave_Include_Paths := -IInclude -IEnclave -I$(OUT) -I$(SGX_SDK)/include \
				 -I$(SGX_SDK)/include/tlibc -I$(SGX_SDK)/include/libcxx \
				 -I$(shell gcc -print-file-name=include)
Enclave_C_Flags := $(Enclave_Include_Paths) -nostdinc -fvisibility=hidden \
			   -fpie -ffunction-sections -fdata-sections \
			   -fstack-protector-strong -msse4.1 $(MITIGATION_CFLAGS) \
			   $(EXTRA_CFLAGS) $(HD_COMMON_CFLAGS) -DBENCH_EXPOSE $(ABL)
Enclave_Cpp_Flags := $(Enclave_C_Flags) -nostdinc++
Enclave_Link_Flags := $(MITIGATION_LDFLAGS) \
	-Wl,-z,relro,-z,now,-z,noexecstack \
	-Wl,--no-undefined -nostdlib -nodefaultlibs -nostartfiles \
	-L$(SGX_TRUSTED_LIBRARY_PATH) \
	-Wl,--whole-archive -lsgx_trts -Wl,--no-whole-archive \
	-Wl,--start-group -lsgx_tstdc -lsgx_tcxx -lsgx_tcrypto \
	-lsgx_tservice -Wl,--end-group \
	-Wl,-Bstatic -Wl,-Bsymbolic -Wl,--no-undefined \
	-Wl,-pie,-eenclave_entry -Wl,--export-dynamic \
	-Wl,--defsym,__ImageBase=0 -Wl,--gc-sections \
	-Wl,--version-script=Enclave/Enclave.lds

ENC_SRCS := Enclave/bench_h3b.cpp Enclave/hd_circuit_oram.cpp
APP_SRC := App/bench_h3b_app.cpp
EDL := bench_h3b.edl
ENC_OBJS := $(patsubst Enclave/%.cpp,$(OUT)/%.o,$(ENC_SRCS))

all: $(OUT)/app $(OUT)/enclave.signed.so

$(OUT)/Enclave_t.c: $(EDL)
	@mkdir -p $(OUT)
	@cp $(EDL) $(OUT)/Enclave.edl && cd $(OUT) && $(SGX_EDGER8R) --trusted --untrusted Enclave.edl --search-path ../../Enclave --search-path ../../Include --search-path $(SGX_SDK)/include
$(OUT)/Enclave_u.c: $(OUT)/Enclave_t.c

$(OUT)/Enclave_t.o: $(OUT)/Enclave_t.c
	$(CC) $(SGX_COMMON_CFLAGS) $(Enclave_C_Flags) -c $< -o $@
$(OUT)/%.o: Enclave/%.cpp $(OUT)/Enclave_t.c
	$(CXX) $(SGX_COMMON_CXXFLAGS) $(Enclave_Cpp_Flags) -c $< -o $@
$(OUT)/enclave.so: $(OUT)/Enclave_t.o $(ENC_OBJS)
	$(CXX) $^ -o $@ $(Enclave_Link_Flags)
$(OUT)/enclave.signed.so: $(OUT)/enclave.so
	@test -f Enclave/Enclave_private_test.pem || openssl genrsa -out Enclave/Enclave_private_test.pem -3 3072
	$(SGX_ENCLAVE_SIGNER) sign -key Enclave/Enclave_private_test.pem -enclave $< -out $@ -config $(BENCH_CFG)
$(OUT)/Enclave_u.o: $(OUT)/Enclave_u.c
	$(CC) $(SGX_COMMON_CFLAGS) $(App_C_Flags) -c $< -o $@
$(OUT)/app: $(OUT)/Enclave_u.o $(APP_SRC) App/bench_common_app.h
	$(CXX) $(SGX_COMMON_CXXFLAGS) $(App_C_Flags) -I$(OUT) $(APP_SRC) $(OUT)/Enclave_u.o -o $@ $(App_Link_Flags)
