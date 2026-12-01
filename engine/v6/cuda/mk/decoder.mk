# decoder (Inkling looped MoE, Q4_g64)
ENGINE_CU += src/dec_linear.cu src/dec_ops.cu src/decoder.cu
DEC_OBJS := $(BUILD)/dec_linear.o $(BUILD)/dec_ops.o $(BUILD)/decoder.o

TESTS += $(BUILD)/test_decoder

$(BUILD)/test_decoder: $(BUILD)/tests/test_decoder.o $(DEC_OBJS)
	$(NVCC) $(ARCH) -o $@ $^ $(LDLIBS)

$(BUILD)/bench_gemv: $(BUILD)/tests/bench_gemv.o $(DEC_OBJS)
	$(NVCC) $(ARCH) -o $@ $^ $(LDLIBS)
