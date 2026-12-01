# audio front-end (src/audio.cu) and its reference test
ENGINE_CU += src/audio.cu
TESTS += $(BUILD)/test_audio
LDLIBS += $(if $(findstring -lcublasLt,$(LDLIBS)),,-lcublasLt)

$(BUILD)/test_audio: $(BUILD)/tests/test_audio.o $(BUILD)/audio.o
	$(NVCC) $(ARCH) -o $@ $^ $(LDLIBS)
