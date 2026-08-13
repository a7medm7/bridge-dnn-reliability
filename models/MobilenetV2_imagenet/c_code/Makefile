abs_top_srcdir ?= $(CURDIR)
CC = riscv64-unknown-elf-gcc
LFLAGS := -lm -lgcc
ID_STRING ?= \"mobilenetv2_imagenet\"
src_dir ?= $(CURDIR)

tests = \
	mobilenetv2_imagenet_gemmini \


tests_pk = $(tests:=-pk)


BENCH_COMMON = $(abs_top_srcdir)/../gemmini-rocc-tests/riscv-tests/benchmarks/common
GEMMINI_HEADERS = $(abs_top_srcdir)/../gemmini_sw.h $(abs_top_srcdir)/../gemmini_params_fp32.h $(abs_top_srcdir)/../gemmini_nn.h $(abs_top_srcdir)/../gemmini_testutils.h

CFLAGS := $(CFLAGS) \
	-DPREALLOCATE=1 \
	-DMULTITHREAD=1 \
	-mcmodel=medany \
	-std=gnu99 \
	-O3 \
	-ffast-math \
	-fno-common \
	-fno-builtin-printf \
	-fno-tree-loop-distribute-patterns \
	-march=rv64gc -Wa,-march=rv64gc \
	-lm \
	-lgcc \
	-I$(abs_top_srcdir)/../gemmini-rocc-tests/riscv-tests \
	-I$(abs_top_srcdir)/../gemmini-rocc-tests/riscv-tests/env \
	-I$(abs_top_srcdir)/../gemmini-rocc-tests \
	-I$(BENCH_COMMON) \
	-DID_STRING=$(ID_STRING) \
	-I$(abs_top_srcdir)/..

CFLAGS_PK := \
	$(CFLAGS) \
	-static \
	-DBAREMETAL=1 \


all: $(tests_pk)


%-pk: %.c $(GEMMINI_HEADERS)
	$(CC) $(CFLAGS_PK) $< $(LFLAGS) -o $@



junk += $(tests_pk)
